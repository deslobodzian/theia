import {describe, expect, it} from 'vitest';
import type {AppSnapshot, CameraState, TagDetection, TalosTransportStatus} from '../types';
import {buildContributingCameraSlots} from './FieldFusionView';
import {
  clockNeedsAttention,
  collectTalosPublishedTopics,
  formatTalosPublishAge,
  isTalosTransport,
  sourceMode,
  talosStatus,
} from './telemetryStatus';
import {
  ALERT_HOLD_MS,
  BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS,
  BOARD_DETECTION_LOSS_HOLD_MS,
  createBoardDetectionHysteresisState,
  mergeAndSortLiveTags,
  stabilizeAlerts,
  stabilizeBoardDetection,
  TAG_ROW_HOLD_MS,
  type HeldAlertEntry,
  type HeldTagEntry,
} from './uiStability';

function makeTag(tagId: number, overrides: Partial<TagDetection> = {}): TagDetection {
  return {
    tag_id: tagId,
    family: 'tag36h11',
    hamming: 0,
    decision_margin: 65,
    center_px: [320, 240],
    corners_px: [300, 220, 340, 220, 340, 260, 300, 260],
    range_m: 2.0,
    ambiguity: 0.03,
    reprojection_error_px: 0.35,
    valid: true,
    reject_reason: null,
    in_layout: true,
    ...overrides,
  };
}

describe('uiStability anti-flicker primitives', () => {
  it('sorts live AprilTags deterministically by tag_id and preserves duplicate IDs', () => {
    const held = new Map<number, HeldTagEntry>();
    const {rows, nextExpiryMs} = mergeAndSortLiveTags(
      [
        makeTag(14, {range_m: 3.1}),
        makeTag(2, {range_m: 1.8}),
        makeTag(7, {range_m: 4.5}),
        makeTag(7, {range_m: 1.9}),
      ],
      held,
      1000,
    );

    expect(nextExpiryMs).toBeNull();
    expect(rows.map((r) => [r.tag.tag_id, r.tag.range_m, r.isHeld])).toEqual([
      [2, 1.8, false],
      [7, 1.9, false],
      [7, 4.5, false],
      [14, 3.1, false],
    ]);
    expect(new Set(rows.map((r) => r.key)).size).toBe(rows.length);
  });

  it('holds briefly dropped tags in their sorted slot until TAG_ROW_HOLD_MS expires', () => {
    const held = new Map<number, HeldTagEntry>();
    mergeAndSortLiveTags([makeTag(4), makeTag(11)], held, 1000);

    // Tag #4 drops for 250 ms: stays in slot 0 as isHeld=true instead of jumping #11 up.
    const midDrop = mergeAndSortLiveTags([makeTag(11)], held, 1250);
    expect(midDrop.rows.map((r) => [r.tag.tag_id, r.isHeld])).toEqual([
      [4, true],
      [11, false],
    ]);
    expect(midDrop.nextExpiryMs).toBe(TAG_ROW_HOLD_MS - 250);

    // Tag #4 re-appears at 1400 ms: promoted back to live with updated distance.
    const recovered = mergeAndSortLiveTags(
      [makeTag(4, {range_m: 1.25}), makeTag(11)],
      held,
      1400,
    );
    expect(recovered.rows.map((r) => [r.tag.tag_id, r.tag.range_m, r.isHeld])).toEqual([
      [4, 1.25, false],
      [11, 2.0, false],
    ]);
    expect(recovered.nextExpiryMs).toBeNull();

    // After TAG_ROW_HOLD_MS without tag #4, it is cleanly pruned.
    const expired = mergeAndSortLiveTags([makeTag(11)], held, 1400 + TAG_ROW_HOLD_MS);
    expect(expired.rows.map((r) => [r.tag.tag_id, r.isHeld])).toEqual([[11, false]]);
    expect(expired.nextExpiryMs).toBeNull();
  });

  it('shows alerts immediately (instant-on) and holds cleared alerts briefly to stop boundary strobing', () => {
    interface SampleAlert {
      id: string;
      text: string;
    }
    const held = new Map<string, HeldAlertEntry<SampleAlert>>();

    // Instant-on with 0 ms delay.
    const first = stabilizeAlerts(
      [
        {id: 'a', text: 'spread 0.30'},
        {id: 'b', text: 'unknown #99'},
      ],
      held,
      1000,
    );
    expect(first.items.map((x) => x.id)).toEqual(['a', 'b']);
    expect(first.nextExpiryMs).toBeNull();

    // Alert 'a' clears briefly while 'b' stays active: 'a' holds at order 0 without shifting 'b'.
    const holding = stabilizeAlerts([{id: 'b', text: 'unknown #99'}], held, 1200);
    expect(holding.items.map((x) => x.id)).toEqual(['a', 'b']);
    expect(holding.nextExpiryMs).toBe(ALERT_HOLD_MS - 200);

    // Live updates overwrite held text immediately when alert returns, and a new higher-priority alert inserts first.
    const returned = stabilizeAlerts(
      [
        {id: 'urgent', text: 'disconnected'},
        {id: 'a', text: 'spread 0.42'},
        {id: 'b', text: 'unknown #99'},
      ],
      held,
      1350,
    );
    expect(returned.items.map((x) => x.id)).toEqual(['urgent', 'a', 'b']);
    expect(returned.items[1].text).toBe('spread 0.42');
    expect(returned.nextExpiryMs).toBeNull();

    // After ALERT_HOLD_MS of genuine clear, alert 'a' is removed.
    const cleared = stabilizeAlerts([], held, 1350 + ALERT_HOLD_MS);
    expect(cleared.items).toEqual([]);
    expect(cleared.nextExpiryMs).toBeNull();
  });

  it('keeps Contributing cameras in permanent fixed-order slots regardless of how many contribute', () => {
    const cameras = [
      {stable_key: 'cam-a', name: 'front-left', enabled: true, persisted_offline: false},
      {stable_key: 'cam-b', name: 'front-right', enabled: true, persisted_offline: false},
      {stable_key: 'cam-c', name: 'rear-disabled', enabled: false, persisted_offline: false},
      {stable_key: 'cam-d', name: 'offline-saved', enabled: true, persisted_offline: true},
    ] as unknown as CameraState[];

    const baseFusion = {
      contributing_cameras: ['front-left', 'front-right'],
      contributing_camera_keys: ['cam-a', 'cam-b'],
      per_camera_poses: [],
    } as unknown as AppSnapshot['fusion'];

    expect(buildContributingCameraSlots(cameras, baseFusion)).toEqual([
      {key: 'cam-a', name: 'front-left', active: true},
      {key: 'cam-b', name: 'front-right', active: true},
    ]);

    // Drop to 1 camera: both slots remain in identical order.
    expect(
      buildContributingCameraSlots(cameras, {
        ...baseFusion,
        contributing_cameras: ['front-right'],
        contributing_camera_keys: ['cam-b'],
      }),
    ).toEqual([
      {key: 'cam-a', name: 'front-left', active: false},
      {key: 'cam-b', name: 'front-right', active: true},
    ]);

    // Drop to 0 cameras: both slots remain in identical order, both inactive.
    expect(
      buildContributingCameraSlots(cameras, {
        ...baseFusion,
        contributing_cameras: [],
        contributing_camera_keys: [],
      }),
    ).toEqual([
      {key: 'cam-a', name: 'front-left', active: false},
      {key: 'cam-b', name: 'front-right', active: false},
    ]);
  });

  it('keeps talOS IPC status labels bounded within the fixed 9ch transport pill and deduplicates topics deterministically', () => {
    const baseTalos: TalosTransportStatus = {
      node_name: 'vision',
      connected: true,
      published_topics: ['/vision/state/front_left', '/vision/state/front_right'],
      status_topic: '/vision/status',
      detections_topic: '/vision/event/detections',
      frames_published: 100,
      last_publish_age_ms: 12,
      sim_mode: false,
      sim_pose_active: false,
      sim_occlusion_active: false,
      use_imu_prior: false,
      imu_yaw_topic: '',
    };

    const states = [
      talosStatus(null),
      talosStatus({...baseTalos, connected: false}),
      talosStatus({...baseTalos, connected: true, sim_mode: false}),
      talosStatus({...baseTalos, connected: true, sim_mode: true, sim_pose_active: true}),
      talosStatus({...baseTalos, connected: true, sim_mode: true, sim_pose_active: false}),
    ];
    expect(states).toEqual([
      {severity: 'neutral', label: 'Waiting'},
      {severity: 'fault', label: 'Offline'},
      {severity: 'ok', label: 'Live'},
      {severity: 'ok', label: 'Sim'},
      {severity: 'warn', label: 'Sim Wait'},
    ]);
    for (const s of states) {
      expect(s.label.length).toBeLessThanOrEqual(9);
    }

    expect(formatTalosPublishAge(null)).toBe('—');
    expect(formatTalosPublishAge(14.4)).toBe('14 ms');
    expect(formatTalosPublishAge(1250)).toBe('1.25 s');

    expect(
      collectTalosPublishedTopics({
        ...baseTalos,
        published_topics: ['/vision/state/front_left', '/vision/status', ''],
      }),
    ).toEqual([
      '/vision/state/front_left',
      '/vision/status',
      '/vision/event/detections',
    ]);

    expect(isTalosTransport({robot_transport: 'talos'})).toBe(true);
    expect(isTalosTransport({robot_transport: 'nt4'})).toBe(false);
    expect(isTalosTransport({})).toBe(false);

    // Suppress NT4 clock offset warning in talOS mode while keeping inter-camera spread check
    const clock = {shared_clock: false, clock_domain: 'Monotonic', spread_ms: 2.0, warning: 'NT4 RTT'};
    expect(clockNeedsAttention(clock, false)).toBe(true);
    expect(clockNeedsAttention(clock, true)).toBe(false);
    expect(clockNeedsAttention({...clock, spread_ms: 65}, true)).toBe(true);

    expect(
      sourceMode(
        {
          robot_transport: 'talos',
          demo_mode: false,
          sim_mode: false,
          replay_mode: false,
          talos: {...baseTalos, sim_mode: true},
        } as unknown as AppSnapshot,
        'live',
      ),
    ).toBe('Simulation');
  });

  it('stabilizes calibration board detection across brief dropouts, sustained loss, noise spikes, and resets', () => {
    const state = createBoardDetectionHysteresisState();

    // 1. Initializes immediately on mount/session start without debounce delay
    const init = stabilizeBoardDetection(true, state, 1000);
    expect(init).toEqual({displayedDetected: true, nextUpdateMs: null});

    // 2. Brief board dropout (< BOARD_DETECTION_LOSS_HOLD_MS) holds detected state cleanly
    const drop1 = stabilizeBoardDetection(false, state, 1100);
    expect(drop1.displayedDetected).toBe(true);
    expect(drop1.nextUpdateMs).toBe(BOARD_DETECTION_LOSS_HOLD_MS);

    const drop2 = stabilizeBoardDetection(false, state, 1400);
    expect(drop2.displayedDetected).toBe(true);
    expect(drop2.nextUpdateMs).toBe(BOARD_DETECTION_LOSS_HOLD_MS - 300);

    // 3. Recovery before threshold cancels pending loss without ever flashing searching
    const recovered = stabilizeBoardDetection(true, state, 1450);
    expect(recovered).toEqual({displayedDetected: true, nextUpdateMs: null});

    // 4. Sustained loss >= BOARD_DETECTION_LOSS_HOLD_MS switches to searching
    stabilizeBoardDetection(false, state, 2000);
    const sustained = stabilizeBoardDetection(
      false,
      state,
      2000 + BOARD_DETECTION_LOSS_HOLD_MS,
    );
    expect(sustained).toEqual({displayedDetected: false, nextUpdateMs: null});

    // 5. Brief 1-frame acquire spike (< BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS) is filtered out
    const spike = stabilizeBoardDetection(true, state, 2600);
    expect(spike.displayedDetected).toBe(false);
    expect(spike.nextUpdateMs).toBe(BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS);
    const backToMissing = stabilizeBoardDetection(false, state, 2650);
    expect(backToMissing).toEqual({displayedDetected: false, nextUpdateMs: null});

    // 6. Sustained detection >= BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS acquires cleanly
    stabilizeBoardDetection(true, state, 3000);
    const acquired = stabilizeBoardDetection(
      true,
      state,
      3000 + BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS,
    );
    expect(acquired).toEqual({displayedDetected: true, nextUpdateMs: null});

    // 7. Reset state (simulating camera/session switch) reflects raw state immediately
    const resetState = createBoardDetectionHysteresisState();
    expect(stabilizeBoardDetection(false, resetState, 4000)).toEqual({
      displayedDetected: false,
      nextUpdateMs: null,
    });
  });
});
