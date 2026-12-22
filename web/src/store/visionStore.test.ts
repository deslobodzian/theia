import {describe, expect, it, vi} from 'vitest';
import {
  TransportError,
  type VisionTransport,
  type VisionTransportCallbacks,
} from '../protocol/visionClient';
import {createVisionStore, DEFAULT_OVERLAY_OPTIONS} from './visionStore';
import {
  STALE_FRAME_THRESHOLD_MS,
  THUMB_STALE_THRESHOLD_MS,
  type AppSnapshot,
  type CameraState,
  type Vis2Packet,
} from '../types';

function makeCamera(key: string, overrides: Partial<CameraState> = {}): CameraState {
  return {
    stable_key: key,
    camera_id: 0,
    name: key,
    usb_port: 'usb-1',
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
    latency_ms: 1.5,
    frame_age_ms: 15,
    estimated_bitrate_kbps: 200,
    frames_captured: 10,
    frames_processed: 10,
    frames_dropped: 0,
    visible_tag_count: 1,
    requested_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    capabilities: {
      manual_exposure_supported: true,
      manual_gain_supported: true,
      min_exposure_ms: 0.1,
      max_exposure_ms: 100,
      min_gain: 0,
      max_gain: 100,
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
      x_m: 0,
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

function makeSnapshot(cameras: CameraState[]): AppSnapshot {
  return {
    version: '1.1.0',
    gpu_available: true,
    demo_mode: false,
    match_lock: false,
    unsaved_changes: false,
    config_path: '/tmp/config.json',
    bandwidth_kbps: 400,
    bandwidth_cap_kbps: 4000,
    active_fault_scenario: 'none',
    active_fault_camera: null,
    system_health: {
      os_uptime_s: 120,
      process_uptime_s: 60,
      rebooted_recently: false,
      thermal_state: 'Nominal',
      cpu_pct: 12,
      memory_mb: 128,
    },
    field: {name: '2026 FRC Rebuilt Welded', length_m: 16.541, width_m: 8.069, tags: []},
    nt4: {
      enabled: true,
      connected: true,
      clock_synced: true,
      resolved_address: '10.0.0.2:5810',
      server_host: '',
      server_port: 5810,
      team_number: 1,
      table_prefix: '/vision',
      publishing_active: true,
      last_publish_age_ms: 10,
      server_offset_us: 0,
      frames_published: 50,
      warning: null,
    },
    clock_sync: {shared_clock: true, clock_domain: 'monotonic', spread_ms: 1.0, warning: null},
    fusion: {
      valid: true,
      pose_2d: {x_m: 2, y_m: 2, yaw_rad: 0},
      pose_3d: {x_m: 2, y_m: 2, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
      x_std_m: 0.05,
      y_std_m: 0.05,
      yaw_std_rad: 0.02,
      contributing_cameras: cameras.map((c) => c.name),
      contributing_camera_keys: cameras.map((c) => c.stable_key),
      per_camera_poses: [],
      max_disagreement_m: 0,
      max_disagreement_deg: 0,
      disagreement_threshold_m: 0.35,
      disagreement_threshold_deg: 8,
      disagreement_alert: false,
    },
    devices: [],
    recording: {output_dir: '/tmp/rec', frames_written: 0, bytes_written: 0},
    cameras,
  };
}

function makePacket(key: string, seq: number, ageMs: number): Vis2Packet {
  return {
    version: 2,
    flags: 0,
    isThumb: true,
    isJpeg: false,
    width: 320,
    height: 180,
    sourceWidth: 1280,
    sourceHeight: 720,
    pixels: new Uint8Array(0),
    meta: {
      stable_key: key,
      camera_name: key,
      is_thumb: true,
      is_jpeg: false,
      source_width: 1280,
      source_height: 720,
      stream_width: 320,
      stream_height: 180,
      frame_age_ms: ageMs,
      actual_fps: 60,
      latency_ms: 1.4,
      estimated_bitrate_kbps: 150,
      status: 'ok',
      os_fault: 'none',
      identify_active: false,
      calibrated_for_resolution: true,
      result: {
        camera_id: 0,
        camera_name: key,
        sequence: seq,
        capture_ns: seq * 16_000_000,
        frame_age_ms: ageMs,
        process_us: 1400,
        gpu_us: 600,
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
          timestamp_ns: seq * 16_000_000,
          x_m: 2,
          y_m: 2,
          z_m: 0,
          yaw_rad: 0,
          qw: 1,
          qx: 0,
          qy: 0,
          qz: 0,
          x_std_m: 0.05,
          y_std_m: 0.05,
          yaw_std_rad: 0.02,
          reproj_rms_px: 0.2,
          ambiguity_ratio: 0.05,
          tag_count: 2,
          rejected_tag_count: 0,
          used_imu_prior: false,
        },
      },
    },
  };
}

function makeDummyTransport(): {
  transport: VisionTransport;
  callbacks: () => VisionTransportCallbacks | null;
} {
  let cb: VisionTransportCallbacks | null = null;
  const transport = {
    mode: 'live',
    start(c: VisionTransportCallbacks) {
      cb = c;
      c.onConnectionChange('connected');
    },
    stop() {
      cb = null;
    },
    setStreamSelection() {},
  } as unknown as VisionTransport;
  return {transport, callbacks: () => cb};
}

describe('VisionStore non-ratcheting frame age & replay isolation', () => {
  it.each(['field', 'match'] as const)('keeps %s pose timing independent of video', (view) => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    try {
      const snap = makeSnapshot([makeCamera('cam-a')]);
      store.applySnapshot(snap, 1000);
      store.setStreamSelection('cam-a', view);
      const pose = {...snap.fusion, timestamp_ns: 1200000000};
      dummy.callbacks()!.onFusion!(pose, 18, 1218);
      expect(store.getLatestFusion()).toBe(pose);
      expect(store.computedFusionAgeMs(1220)).toBe(20);
      const packet = makePacket('cam-a', 1, 10);
      packet.meta.fusion = snap.fusion;
      store.ingestPacket(packet, 1250);
      store.applySnapshot(snap, 1280);
      expect(store.getLatestFusion()).toBe(pose);
      expect(store.computedFusionAgeMs(1800)).toBe(600);
      expect(store.computedCameraPoseAgeMs('cam-a', 22, 1800)).toBe(604);
      dummy.callbacks()!.onFusion!({...pose, valid: false}, 0, 1801);
      expect(store.getLatestFusion()?.valid).toBe(false);
      store.setStreamSelection('cam-a', 'overview');
      store.ingestPacket(makePacket('cam-a', 2, 10), 1820);
      store.applySnapshot(snap, 1830);
      dummy.callbacks()!.onFusion!(pose, 10, 1840);
      expect(store.getLatestFusion()).toBe(snap.fusion);
    } finally {
      store.stop();
    }
  });

  it('never ratchets snapshot.cameras[].frame_age_ms or status upward and recovers immediately after a packet gap', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();

    const snap = makeSnapshot([makeCamera('cam-a', {frame_age_ms: 15, status: 'ok'})]);
    store.applySnapshot(snap, 1000);

    // Normal 400 ms thumbnails: fresh packet at t=1400 with server age 12 ms
    store.ingestPacket(makePacket('cam-a', 1, 12), 1400);
    expect(store.computedFrameAgeMs('cam-a', 1410)).toBe(22);

    // 600 ms gap -> STALE at t=2000 (12 + 600 = 612 ms)
    expect(store.computedFrameAgeMs('cam-a', 2000)).toBe(612);

    // Snapshot itself was NEVER mutated upward by mergeHighRateTelemetryIntoSnapshot
    const snapCamAfterGap = store.getUiState().snapshot!.cameras[0];
    expect(snapCamAfterGap.frame_age_ms).toBe(15);
    expect(snapCamAfterGap.status).toBe('ok');

    // Fresh packet arrives at t=2020 -> immediately recovers to fresh age (10 + 10 = 20 ms)
    store.ingestPacket(makePacket('cam-a', 2, 10), 2020);
    expect(store.computedFrameAgeMs('cam-a', 2030)).toBe(20);
    expect(store.getUiState().snapshot!.cameras[0].status).toBe('ok');

    store.stop();
  });

  it('separates late video from a stale camera using current server evidence', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    const snapWith = (patch: Parameters<typeof makeCamera>[1]) =>
      makeSnapshot([makeCamera('cam-a', {frame_age_ms: 15, status: 'ok', ...patch})]);
    store.applySnapshot(snapWith({}), 1000);
    store.ingestPacket(makePacket('cam-a', 1, 12), 1000);
    expect(store.isVideoDelayed('cam-a', 1100)).toBe(false);

    // Video silent, but a newer snapshot says the camera is healthy.
    store.applySnapshot(snapWith({}), 4000);
    expect(store.isVideoDelayed('cam-a', 5000)).toBe(true);
    // Server evidence expired: fail closed to stale.
    expect(store.isVideoDelayed('cam-a', 8000)).toBe(false);
    // Server itself reports the stall.
    store.applySnapshot(snapWith({status: 'stale', frame_age_ms: 900}), 8000);
    expect(store.isVideoDelayed('cam-a', 8100)).toBe(false);
    store.stop();
  });

  it('uses server snapshot frame_age_ms when stream is paused and live-connected', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();

    const pausedCam = makeCamera('cam-paused', {
      status: 'ok',
      frame_age_ms: 25,
      stream: {enabled: false, max_fps: 15, scale: 0.5, quality: 72},
    });
    store.applySnapshot(makeSnapshot([pausedCam]), 1000);
    expect(store.computedFrameAgeMs('cam-paused', 1200)).toBe(25);

    // Server reports paused camera froze -> immediately reflects server age
    const stalePausedCam = makeCamera('cam-paused', {
      status: 'stale',
      frame_age_ms: 4000,
      stream: {enabled: false, max_fps: 15, scale: 0.5, quality: 72},
    });
    store.applySnapshot(makeSnapshot([stalePausedCam]), 2000);
    expect(store.computedFrameAgeMs('cam-paused', 2050)).toBe(4000);

    store.stop();
  });

  it('tracks fused pose age across contributing cameras', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();

    store.applySnapshot(makeSnapshot([makeCamera('cam-a')]), 1000);
    store.ingestPacket(makePacket('cam-a', 1, 10), 1000);
    expect(store.computedFusionAgeMs(1020)).toBe(30);
    expect(store.computedFusionAgeMs(1600)).toBe(610);
    store.stop();
  });

  it('loads replay transport lazily only when switching to replay mode', async () => {
    const dummy = makeDummyTransport();
    const replayDummy = makeDummyTransport();
    let replayCalls = 0;
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
      createReplayTransport: async () => {
        replayCalls += 1;
        return replayDummy.transport;
      },
    });
    store.start();
    expect(replayCalls).toBe(0);

    store.setTransportMode('replay');
    await Promise.resolve();
    expect(replayCalls).toBe(1);
    expect(store.getUiState().transportMode).toBe('replay');

    store.stop();
  });

  it('normalizes camera states in applySnapshot with fail-closed rules', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();

    const snap = makeSnapshot([
      makeCamera('cam-missing-status', {
        status: undefined as unknown as CameraState['status'],
      }),
      makeCamera('cam-disabled', {enabled: false, status: 'ok'}),
      makeCamera('cam-fault', {os_fault: 'device_in_use', status: 'ok'}),
      makeCamera('cam-stale', {frame_age_ms: 850, status: 'ok'}),
    ]);

    store.applySnapshot(snap, 1000);
    const cams = store.getUiState().snapshot!.cameras;
    expect(cams[0].status).toBe('unknown');
    expect(cams[1].status).toBe('disabled');
    expect(cams[2].status).toBe('fault');
    expect(cams[3].status).toBe('stale');

    store.stop();
  });

  it('drives staleWatchTimer via setInterval to tick UI updates when packets halt', () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(10_000);
      vi.advanceTimersByTime(100);
      const dummy = makeDummyTransport();
      const store = createVisionStore({
        initialMode: 'live',
        uiThrottleMs: 0,
        createLiveTransport: () => dummy.transport,
      });
      let notifyCount = 0;
      const unsub = store.subscribe(() => {
        notifyCount += 1;
      });
      store.start();

      store.applySnapshot(makeSnapshot([makeCamera('cam-a', {frame_age_ms: 10, status: 'ok'})]));
      // Primary full-rate stream on Detail view uses STALE_FRAME_THRESHOLD_MS (500 ms).
      store.setStreamSelection('cam-a', 'detail');
      const primaryPkt = makePacket('cam-a', 1, 10);
      primaryPkt.isThumb = false;
      primaryPkt.meta.is_thumb = false;
      store.ingestPacket(primaryPkt);
      const revAfterPacket = store.getUiState().revision;
      const countAfterPacket = notifyCount;

      // At +400 ms (age 410 <= 500, link silence 400 < 1000): timer hasn't fired yet
      vi.advanceTimersByTime(400);
      expect(store.getUiState().revision).toBe(revAfterPacket);

      // At +500 ms (first setInterval tick: age = 510 > 500): staleWatchTimer fires and notifies UI
      vi.advanceTimersByTime(100);
      expect(notifyCount).toBeGreaterThan(countAfterPacket);
      expect(store.getUiState().revision).toBeGreaterThan(revAfterPacket);
      expect(store.getUiState().snapshot!.cameras[0].estimated_bitrate_kbps).toBe(0);

      // On Overview thumbnail stream (isThumb = true), 800 ms gap keeps bitrate live; >2000 ms zeroes bitrate.
      store.setStreamSelection('cam-a', 'overview');
      store.ingestPacket(makePacket('cam-a', 2, 10));
      vi.advanceTimersByTime(800);
      expect(store.getUiState().snapshot!.cameras[0].estimated_bitrate_kbps).toBe(150);
      vi.advanceTimersByTime(1300);
      expect(store.getUiState().snapshot!.cameras[0].estimated_bitrate_kbps).toBe(0);

      unsub();
      store.stop();
    } finally {
      vi.useRealTimers();
    }
  });

  it('forwards match-lock unlock options (confirm / unlockToken) to transport', async () => {
    const calls: Array<{locked: boolean; opts?: {unlockToken?: string; confirm?: boolean}}> = [];
    const snap = makeSnapshot([makeCamera('cam-a')]);
    const transport = {
      mode: 'live',
      start(c: VisionTransportCallbacks) {
        c.onConnectionChange('connected');
      },
      stop() {},
      setStreamSelection() {},
      async setMatchLock(
        locked: boolean,
        opts?: {unlockToken?: string; confirm?: boolean},
      ) {
        calls.push({locked, opts});
        return {...snap, match_lock: locked};
      },
    } as unknown as VisionTransport;

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => transport,
    });
    store.start();

    await store.setMatchLock(false, {confirm: true});
    await store.setMatchLock(false, {unlockToken: 'pit-secret', confirm: true});
    expect(calls).toEqual([
      {locked: false, opts: {confirm: true}},
      {locked: false, opts: {unlockToken: 'pit-secret', confirm: true}},
    ]);

    store.stop();
  });

  it('prevents an in-flight JPEG decode from clobbering a newer Gray8 frame and defers JPEG dimensions until commit', async () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();

    let resolveBitmap!: (bmp: ImageBitmap) => void;
    const origCreateImageBitmap = globalThis.createImageBitmap;
    globalThis.createImageBitmap = vi.fn(
      () =>
        new Promise<ImageBitmap>((resolve) => {
          resolveBitmap = resolve;
        }),
    ) as typeof createImageBitmap;

    try {
      const jpegPkt: Vis2Packet = {
        ...makePacket('cam-a', 1, 10),
        isJpeg: true,
        width: 640,
        height: 360,
        pixels: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
      };
      store.ingestPacket(jpegPkt, 1000);
      const buf = store.getCameraBuffer('cam-a')!;
      expect(buf.decodeInFlight).toBe(true);
      // Width/height deferred until async bitmap commits
      expect(buf.width).toBe(0);
      expect(buf.height).toBe(0);

      // Newer Gray8 frame arrives while JPEG createImageBitmap is still pending
      const grayBytes = new Uint8Array(16 * 12).fill(128);
      const grayPkt: Vis2Packet = {
        ...makePacket('cam-a', 2, 10),
        isJpeg: false,
        width: 16,
        height: 12,
        pixels: grayBytes,
      };
      store.ingestPacket(grayPkt, 1016);
      expect(buf.isJpegFrame).toBe(false);
      expect(buf.decodeInFlight).toBe(false);
      expect(buf.width).toBe(16);
      expect(buf.height).toBe(12);

      // Stale JPEG decode resolves afterward: bitmap MUST be closed and NOT clobber Gray8
      let closed = false;
      const staleBmp = {
        width: 640,
        height: 360,
        close() {
          closed = true;
        },
      } as unknown as ImageBitmap;
      resolveBitmap(staleBmp);
      await Promise.resolve();
      await Promise.resolve();

      expect(closed).toBe(true);
      expect(buf.bitmap).toBeNull();
      expect(buf.isJpegFrame).toBe(false);
      expect(buf.width).toBe(16);
      expect(buf.height).toBe(12);
    } finally {
      globalThis.createImageBitmap = origCreateImageBitmap;
      store.stop();
    }
  });

  it('resets scratchCanvas dimensions to 0x0 on buffer disposal and notifies listeners when runAction clears lastError', async () => {
    let failNext = true;
    const transport = {
      mode: 'live',
      start(c: VisionTransportCallbacks) {
        c.onConnectionChange('connected');
      },
      stop() {},
      setStreamSelection() {},
      async exportConfig() {
        if (failNext) {
          failNext = false;
          throw new Error('temporary failure');
        }
        return {schema_version: 1};
      },
    } as unknown as VisionTransport;

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => transport,
    });
    store.start();

    store.ingestPacket(
      {
        ...makePacket('cam-a', 1, 10),
        width: 8,
        height: 6,
        pixels: new Uint8Array(48).fill(64),
      },
      1000,
    );
    const buf = store.getCameraBuffer('cam-a')!;
    const fakeScratch = {width: 8, height: 6} as HTMLCanvasElement;
    buf.scratchCanvas = fakeScratch;

    // First action records an error
    expect(await store.exportConfig()).toBeNull();
    expect(store.getUiState().lastError).toBe('temporary failure');

    // Second action succeeds without emitting a snapshot -> subscribers MUST still be notified of cleared error
    let notifications = 0;
    const unsub = store.subscribe(() => {
      notifications += 1;
    });
    expect(await store.exportConfig()).toEqual({schema_version: 1});
    expect(store.getUiState().lastError).toBeNull();
    expect(notifications).toBeGreaterThanOrEqual(1);
    unsub();

    // Disposing buffers resets scratchCanvas backing store dimensions to 0x0
    store.stop();
    expect(fakeScratch.width).toBe(0);
    expect(fakeScratch.height).toBe(0);
    expect(buf.scratchCanvas).toBeNull();
  });

  it('uses THUMB_STALE_THRESHOLD_MS for throttled Overview thumbnails while tightening to 500 ms for primary streams, server stalls, and link drops', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    try {
      const camA = makeCamera('cam-a', {frame_age_ms: 18, status: 'ok'});
      const camB = makeCamera('cam-b', {frame_age_ms: 20, status: 'ok'});
      store.applySnapshot(makeSnapshot([camA, camB]), 1000);
      store.setStreamSelection('cam-a', 'overview');

      // Overview thumbnail packets (isThumb = true)
      store.ingestPacket(makePacket('cam-a', 1, 18), 1000);
      expect(store.staleThresholdMsForCamera('cam-a')).toBe(THUMB_STALE_THRESHOLD_MS);
      // 800 ms jitter gap on a healthy Overview thumbnail is below THUMB_STALE_THRESHOLD_MS (2000 ms)
      expect(store.computedFrameAgeMs('cam-a', 1800)).toBe(818);
      expect(store.computedFrameAgeMs('cam-a', 1800)).toBeLessThanOrEqual(
        store.staleThresholdMsForCamera('cam-a'),
      );
      // Genuine thumbnail freeze past 2000 ms still trips stale
      expect(store.computedFrameAgeMs('cam-a', 3100)).toBeGreaterThan(
        store.staleThresholdMsForCamera('cam-a'),
      );

      // Switching Overview -> Detail stays protected while buffer still holds last thumbnail
      store.setStreamSelection('cam-a', 'detail');
      expect(store.staleThresholdMsForCamera('cam-a')).toBe(THUMB_STALE_THRESHOLD_MS);

      // Once a primary full-rate (isThumb = false) packet arrives on Detail, threshold tightens to 500 ms
      const primaryPkt = makePacket('cam-a', 2, 16);
      primaryPkt.isThumb = false;
      primaryPkt.meta.is_thumb = false;
      store.ingestPacket(primaryPkt, 2000);
      expect(store.staleThresholdMsForCamera('cam-a')).toBe(STALE_FRAME_THRESHOLD_MS);
      // Background non-selected camera in Detail still receives thumbnails and keeps 2000 ms threshold
      expect(store.staleThresholdMsForCamera('cam-b')).toBe(THUMB_STALE_THRESHOLD_MS);

      // Server-reported camera stall immediately drops threshold back to 500 ms even on Overview
      store.setStreamSelection('cam-a', 'overview');
      store.applySnapshot(
        makeSnapshot([
          makeCamera('cam-a', {frame_age_ms: 820, status: 'stale'}),
          camB,
        ]),
        2200,
      );
      expect(store.staleThresholdMsForCamera('cam-a')).toBe(STALE_FRAME_THRESHOLD_MS);

      // WebSocket drop tightens all cameras back to 500 ms immediately
      store.applySnapshot(makeSnapshot([camA, camB]), 2400);
      expect(store.staleThresholdMsForCamera('cam-b')).toBe(THUMB_STALE_THRESHOLD_MS);
      dummy.callbacks()!.onConnectionChange('reconnecting');
      expect(store.staleThresholdMsForCamera('cam-b')).toBe(STALE_FRAME_THRESHOLD_MS);
    } finally {
      store.stop();
    }
  });

  it('keeps routine calibration duplicate-pose rejections local without touching global lastError while surfacing blocking faults immediately', async () => {
    const snap = makeSnapshot([makeCamera('cam-a')]);
    let behavior: 'duplicate' | 'locked' | 'server_error' | 'ok' = 'duplicate';
    const transport = {
      mode: 'live',
      start(c: VisionTransportCallbacks) {
        c.onConnectionChange('connected');
      },
      stop() {},
      setStreamSelection() {},
      async calibrateCapture() {
        if (behavior === 'duplicate') {
          throw new TransportError(
            400,
            'board pose is too similar to an existing sample; move or tilt the board before capturing',
          );
        }
        if (behavior === 'locked') {
          throw new TransportError(423, 'Match Lock is active', true);
        }
        if (behavior === 'server_error') {
          throw new TransportError(500, 'Internal solver error');
        }
        return snap;
      },
    } as unknown as VisionTransport;

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => transport,
    });
    store.start();
    try {
      let notifications = 0;
      const unsub = store.subscribe(() => {
        notifications += 1;
      });

      // Repeated duplicate-pose rejections MUST NOT touch global lastError or churn header notifications
      for (let i = 0; i < 3; i++) {
        const res = await store.calibrateCapture('cam-a');
        expect(res.accepted).toBe(false);
        expect(res.blocking).toBe(false);
        expect(res.rejectionKind).toBe('duplicate_pose');
        expect(res.rejectionMessage).toContain('Move or tilt');
        expect(store.getUiState().lastError).toBeNull();
      }
      expect(notifications).toBe(0);

      // Blocking Match Lock fault surfaces immediately to global lastError
      behavior = 'locked';
      const lockedRes = await store.calibrateCapture('cam-a');
      expect(lockedRes.accepted).toBe(false);
      expect(lockedRes.blocking).toBe(true);
      expect(store.getUiState().lastError).toBe('Match Lock is active');
      expect(store.getUiState().lastErrorLocked).toBe(true);

      // Subsequent routine duplicate rejection does not clear/reflash an existing blocking fault
      behavior = 'duplicate';
      const dupDuringFault = await store.calibrateCapture('cam-a');
      expect(dupDuringFault.blocking).toBe(false);
      expect(store.getUiState().lastError).toBe('Match Lock is active');

      // Accepted capture clears global error cleanly
      behavior = 'ok';
      const okRes = await store.calibrateCapture('cam-a');
      expect(okRes.accepted).toBe(true);
      expect(okRes.blocking).toBe(false);
      expect(store.getUiState().lastError).toBeNull();

      // Server 500 surfaces immediately as blocking fault
      behavior = 'server_error';
      const errRes = await store.calibrateCapture('cam-a');
      expect(errRes.blocking).toBe(true);
      expect(store.getUiState().lastError).toBe('Internal solver error');

      unsub();
    } finally {
      store.stop();
    }
  });

  it('defaults showDepth to true and exposes refreshModels() and uploadModel(file) updating snapshot.ml_capabilities', async () => {
    expect(DEFAULT_OVERLAY_OPTIONS.showDepth).toBe(true);

    const snap = makeSnapshot([makeCamera('cam-a')]);
    const transport = {
      mode: 'live',
      start(c: VisionTransportCallbacks) {
        c.onConnectionChange('connected');
      },
      stop() {},
      setStreamSelection() {},
      async listModels() {
        return {
          models_dir: '/models',
          runtimes: [
            {
              runtime: 'coreml',
              display_name: 'Apple CoreML',
              available: true,
              supported_extensions: ['.mlpackage'],
              status_note: 'Ready',
            },
          ],
          compute_units: ['all', 'cpu_and_ne', 'cpu_and_gpu', 'cpu_only'],
          models: [
            {
              name: 'yolo.mlpackage',
              path: 'yolo.mlpackage',
              runtime: 'coreml',
              format: '.mlpackage',
              size_bytes: 4096,
              modified_iso: '2026-04-01T00:00:00Z',
            },
          ],
        };
      },
      async uploadModel(file: File) {
        const entry = {
          name: file.name,
          path: file.name,
          runtime: 'coreml',
          format: '.mlmodel',
          size_bytes: file.size,
          modified_iso: '2026-04-01T00:01:00Z',
        };
        return {
          model: entry,
          models: [
            {
              name: 'yolo.mlpackage',
              path: 'yolo.mlpackage',
              runtime: 'coreml',
              format: '.mlpackage',
              size_bytes: 4096,
              modified_iso: '2026-04-01T00:00:00Z',
            },
            entry,
          ],
        };
      },
    } as unknown as VisionTransport;

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => transport,
    });
    store.start();
    try {
      store.applySnapshot(snap, 1000);
      const caps = await store.refreshModels();
      expect(caps?.models).toHaveLength(1);
      expect(store.getUiState().snapshot?.ml_capabilities?.models_dir).toBe('/models');

      const file = new File([new Uint8Array([1, 2, 3])], 'depth.mlmodel');
      const uploaded = await store.uploadModel(file);
      expect(uploaded?.model.name).toBe('depth.mlmodel');
      expect(store.getUiState().snapshot?.ml_capabilities?.models).toHaveLength(2);
    } finally {
      store.stop();
    }
  });

  it('deduplicates repeated initial 403 poll errors and clears startup error automatically once the first snapshot arrives', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    try {
      let notifications = 0;
      const unsub = store.subscribe(() => {
        notifications += 1;
      });

      const forbiddenErr = new TransportError(
        403,
        'Host header rejected (403): forbidden Host header.',
        false,
        'forbidden Host header',
      );
      dummy.callbacks()!.onError!(forbiddenErr);
      expect(store.getUiState().lastErrorStatus).toBe(403);
      expect(store.getUiState().lastErrorCode).toBe('forbidden Host header');
      expect(notifications).toBe(1);

      // Identical consecutive poll error does not churn React subscribers
      dummy.callbacks()!.onError!(
        new TransportError(
          403,
          'Host header rejected (403): forbidden Host header.',
          false,
          'forbidden Host header',
        ),
      );
      expect(notifications).toBe(1);

      // First snapshot clears the startup connection error automatically
      const snap = makeSnapshot([makeCamera('cam-a')]);
      store.applySnapshot(snap, 1000);
      expect(store.getUiState().snapshot).not.toBeNull();
      expect(store.getUiState().lastError).toBeNull();
      expect(store.getUiState().lastErrorStatus).toBeNull();

      // Post-connect errors are preserved across background snapshot updates until explicitly cleared
      dummy.callbacks()!.onError!(new TransportError(500, 'Disk full', false));
      expect(store.getUiState().lastError).toBe('Disk full');
      store.applySnapshot(snap, 2000);
      expect(store.getUiState().lastError).toBe('Disk full');

      unsub();
    } finally {
      store.stop();
    }
  });

  it('normalizes FMS stream policy/active mode and VH-109 radio limit on snapshots and updates policy via setFmsStreamPolicy', async () => {
    let locked = false;
    const dummy = makeDummyTransport();
    (dummy.transport as unknown as {
      setFmsStreamPolicy: (policy: 'low_bw' | 'shed' | 'normal') => Promise<{
        ok: boolean;
        fms_stream_policy: 'low_bw' | 'shed' | 'normal';
        fms_stream_mode_active: 'none' | 'low_bw' | 'shed';
        stream_shed_for_fms: boolean;
      }>;
    }).setFmsStreamPolicy = async (policy) => {
      if (locked) {
        throw new TransportError(423, 'Match Lock active', true);
      }
      return {
        ok: true,
        fms_stream_policy: policy,
        fms_stream_mode_active: policy === 'shed' ? 'shed' : policy === 'low_bw' ? 'low_bw' : 'none',
        stream_shed_for_fms: policy === 'shed',
      };
    };

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    try {
      // Legacy snapshot omitting fms_stream_policy/fms_stream_mode_active/radio_bandwidth_limit_kbps
      const legacySnap = {
        ...makeSnapshot([makeCamera('cam-a')]),
        stream_shed_for_fms: true,
      };
      store.applySnapshot(legacySnap, 1000);
      const afterLegacy = store.getUiState().snapshot!;
      expect(afterLegacy.radio_bandwidth_limit_kbps).toBe(7000);
      expect(afterLegacy.fms_stream_policy).toBe('low_bw');
      expect(afterLegacy.fms_stream_mode_active).toBe('shed');
      expect(afterLegacy.stream_shed_for_fms).toBe(true);

      const res = await store.setFmsStreamPolicy('normal');
      expect(res?.ok).toBe(true);
      const afterNormal = store.getUiState().snapshot!;
      expect(afterNormal.fms_stream_policy).toBe('normal');
      expect(afterNormal.fms_stream_mode_active).toBe('none');
      expect(afterNormal.stream_shed_for_fms).toBe(false);

      locked = true;
      const blocked = await store.setFmsStreamPolicy('shed');
      expect(blocked).toBeNull();
      expect(store.getUiState().lastErrorLocked).toBe(true);
    } finally {
      store.stop();
    }
  });

  it('updates selectedCameraKey when rebindCamera moves the selected offline camera onto a live bus', async () => {
    let locked = false;
    const dummy = makeDummyTransport();
    (dummy.transport as unknown as {
      rebindCamera: (src: string, dst: string, includeCals?: boolean) => Promise<{
        ok: boolean;
        action: 'moved' | 'swapped';
        source_stable_key: string;
        target_stable_key: string;
        camera_name?: string;
        calibrations_copied?: number;
      }>;
    }).rebindCamera = async (src, dst) => {
      if (locked) {
        throw new TransportError(423, 'Match Lock active', true);
      }
      return {
        ok: true,
        action: 'moved',
        source_stable_key: src,
        target_stable_key: dst,
        camera_name: 'Front_Left',
        calibrations_copied: 1,
      };
    };

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    try {
      const offlineCam = makeCamera('cam-old', {persisted_offline: true});
      const liveCam = makeCamera('cam-live-new');
      store.applySnapshot(makeSnapshot([offlineCam, liveCam]), 1000);
      store.setStreamSelection('cam-old', 'detail');
      expect(store.getUiState().selectedCameraKey).toBe('cam-old');

      const res = await store.rebindCamera('cam-old', 'cam-live-new', true);
      expect(res?.action).toBe('moved');
      expect(store.getUiState().selectedCameraKey).toBe('cam-live-new');

      locked = true;
      expect(await store.rebindCamera('cam-old', 'cam-live-new', true)).toBeNull();
      expect(store.getUiState().lastErrorLocked).toBe(true);
    } finally {
      store.stop();
    }
  });

  it('preserves slam summary across partial snapshots omitting slam and ignores mismatched Gray8 lengths', () => {
    const dummy = makeDummyTransport();
    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummy.transport,
    });
    store.start();
    try {
      const fullSnap = makeSnapshot([makeCamera('cam-a')]);
      fullSnap.slam = {
        active: true,
        has_depth_pipeline: true,
        enabled_depth_cameras: ['cam-a'],
        frame_mode: 'field',
        scale_method: 'apriltag',
        scale_confidence: 0.9,
        scale_factor: 1.0,
        scale_shift: 0.0,
        integrated_frames: 42,
        voxel_count: 100,
        occupied_cells: 25,
        version: 7,
        last_update_ns: 1000,
        config: {
          grid_resolution_m: 0.1,
          voxel_size_m: 0.05,
          max_voxels: 24000,
          min_obstacle_z_m: 0.1,
          max_obstacle_z_m: 1.85,
          min_range_m: 0.35,
          max_range_m: 6.5,
          decay_half_life_s: 8.0,
          sample_stride_px: 4,
          fallback_depth_scale_m: 2.5,
          max_depth_edge_grad: 0.1,
          min_voxel_hits: 2,
        },
      };
      store.applySnapshot(fullSnap, 1000);
      expect(store.getUiState().snapshot?.slam?.integrated_frames).toBe(42);

      // Partial snapshot omitting slam preserves the last known slam summary.
      const partialSnap = makeSnapshot([makeCamera('cam-a')]);
      delete partialSnap.slam;
      store.applySnapshot(partialSnap, 2000);
      expect(store.getUiState().snapshot?.slam?.integrated_frames).toBe(42);

      // Mismatched Gray8 byte length does not overwrite valid buffer dimensions/pixels.
      const basePkt = makePacket('cam-a', 1, 10);
      store.ingestPacket(
        {...basePkt, isJpeg: false, width: 4, height: 4, pixels: new Uint8Array(16).fill(200)},
        2100,
      );
      expect(store.getCameraBuffer('cam-a')?.pixelLength).toBe(16);
      store.ingestPacket(
        {...basePkt, isJpeg: false, width: 10, height: 10, pixels: new Uint8Array(7)},
        2200,
      );
      expect(store.getCameraBuffer('cam-a')?.pixelLength).toBe(16);
      expect(store.getCameraBuffer('cam-a')?.width).toBe(4);
    } finally {
      store.stop();
    }
  });
});
