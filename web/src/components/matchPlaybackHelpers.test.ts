import {describe, expect, it} from 'vitest';
import {
  DEFAULT_FMS_STATE,
  DEFAULT_MATCH_RECORDING_CONFIG,
  DEFAULT_MATCH_RECORDING_STATUS,
  MATCH_REC_MAX_DISK_BYTES,
  MATCH_REC_MIN_DISK_BYTES,
  type MatchTelemetrySample,
} from '../types';
import {
  buildMatchVideoElementKey,
  computeContainedVideoRect,
  computeFrameStepSeconds,
  extractEventMarkers,
  extractPhaseSegments,
  findNextEventTime,
  findOverlayFrameAtTime,
  findTelemetrySampleAtTime,
  formatFmsBadge,
  formatMatchBytes,
  formatMatchClock,
  formatMatchStartedUtc,
  formatMatchStatusBadge,
  formatMatchTriggerStatus,
  MATCH_EVENT_DESCRIPTORS,
  shouldFetchMatchOverlays,
  shouldFetchMatchTelemetry,
  validateMatchRecordingConfigDraft,
} from './matchPlaybackHelpers';

function makeSample(
  tS: number,
  opts?: {
    enabled?: boolean;
    autonomous?: boolean;
    events?: string[];
  },
): MatchTelemetrySample {
  return {
    t_s: tS,
    fms: {
      enabled: opts?.enabled ?? true,
      autonomous: opts?.autonomous ?? false,
      fms_attached: true,
      e_stopped: false,
    },
    fusion: {
      valid: true,
      x_m: 1.5,
      y_m: 2.0,
      yaw_deg: 45,
      tag_count: 2,
      max_disagreement_m: 0.03,
      disagreement_alert: false,
      contributing_cameras: ['front-left'],
    },
    cameras: [],
    events: opts?.events ?? [],
  };
}

describe('matchPlaybackHelpers', () => {
  it('locates playhead telemetry samples with O(log N) binary search across edge cases', () => {
    expect(findTelemetrySampleAtTime([], 5)).toBeNull();

    const samples = [
      makeSample(0.0),
      makeSample(1.0),
      makeSample(2.5),
      makeSample(10.0),
      makeSample(15.0),
    ];
    expect(findTelemetrySampleAtTime(samples, -1)?.t_s).toBe(0.0);
    expect(findTelemetrySampleAtTime(samples, Number.NaN)?.t_s).toBe(0.0);
    expect(findTelemetrySampleAtTime(samples, 0.0)?.t_s).toBe(0.0);
    expect(findTelemetrySampleAtTime(samples, 0.99)?.t_s).toBe(0.0);
    expect(findTelemetrySampleAtTime(samples, 1.0)?.t_s).toBe(1.0);
    expect(findTelemetrySampleAtTime(samples, 2.49)?.t_s).toBe(1.0);
    expect(findTelemetrySampleAtTime(samples, 2.5)?.t_s).toBe(2.5);
    expect(findTelemetrySampleAtTime(samples, 9.9)?.t_s).toBe(2.5);
    expect(findTelemetrySampleAtTime(samples, 10.0)?.t_s).toBe(10.0);
    expect(findTelemetrySampleAtTime(samples, 42.0)?.t_s).toBe(15.0);
  });

  it('extracts coalesced AUTO / DISABLED / TELEOP phase segments and deduplicated event markers', () => {
    const samples = [
      makeSample(0, {enabled: true, autonomous: true}),
      makeSample(5, {enabled: true, autonomous: true, events: ['high_ambiguity']}),
      makeSample(5.2, {enabled: true, autonomous: true, events: ['high_ambiguity']}), // deduped (<0.5s)
      makeSample(15, {enabled: false, autonomous: false}),
      makeSample(20, {enabled: true, autonomous: false, events: ['single_tag_rejected']}),
      makeSample(50, {enabled: true, autonomous: false, events: ['disagreement', 'pose_lost']}),
      makeSample(100, {enabled: true, autonomous: false}),
    ];

    const phases = extractPhaseSegments(samples, 100);
    expect(phases).toEqual([
      {phase: 'auto', startS: 0, endS: 15, startPct: 0, widthPct: 15},
      {phase: 'disabled', startS: 15, endS: 20, startPct: 15, widthPct: 5},
      {phase: 'teleop', startS: 20, endS: 100, startPct: 20, widthPct: 80},
    ]);

    const markers = extractEventMarkers(samples, 100);
    expect(markers.map((m) => [m.event, m.tS, m.severity])).toEqual([
      ['high_ambiguity', 5, 'warn'],
      ['single_tag_rejected', 20, 'warn'],
      ['disagreement', 50, 'fault'],
      ['pose_lost', 50, 'fault'],
    ]);

    // Jump to next event (including wrap-around to first occurrence)
    expect(findNextEventTime(samples, 0, 'high_ambiguity')).toBe(5);
    expect(findNextEventTime(samples, 5.2, 'high_ambiguity')).toBe(5); // wraps
    expect(findNextEventTime(samples, 10, 'disagreement')).toBe(50);
    expect(findNextEventTime(samples, 60, 'disagreement')).toBe(50); // wraps
    expect(findNextEventTime(samples, 0, 'nonexistent')).toBeNull();
  });

  it('formats clocks, byte sizes, UTC strings, frame steps, and status/FMS badges deterministically', () => {
    expect(formatMatchClock(0)).toBe('0:00');
    expect(formatMatchClock(150)).toBe('2:30');
    expect(formatMatchClock(65.47, true)).toBe('1:05.4');
    expect(formatMatchClock(-3, true)).toBe('0:00.0');
    expect(formatMatchClock(Number.NaN)).toBe('0:00');

    expect(formatMatchBytes(0)).toBe('0 KB');
    expect(formatMatchBytes(2048)).toBe('2 KB');
    expect(formatMatchBytes(48 * 1024 * 1024)).toBe('48.0 MB');
    expect(formatMatchBytes(2.5 * 1024 * 1024 * 1024)).toBe('2.50 GB');

    expect(formatMatchStartedUtc('2026-03-14T14:22:05Z')).toBe('2026-03-14 14:22:05 UTC');
    expect(formatMatchStartedUtc('')).toBe('—');

    expect(computeFrameStepSeconds(30)).toBeCloseTo(1 / 30, 6);
    expect(computeFrameStepSeconds(0)).toBeCloseTo(1 / 30, 6);

    expect(formatMatchStatusBadge('complete')).toEqual({label: 'COMPLETE', severity: 'ok'});
    expect(formatMatchStatusBadge('recovered')).toEqual({label: 'RECOVERED', severity: 'warn'});
    expect(formatMatchStatusBadge('recording')).toEqual({label: 'RECORDING', severity: 'fault'});

    expect(formatMatchTriggerStatus(DEFAULT_MATCH_RECORDING_STATUS).label).toBe('ARMED');
    expect(
      formatMatchTriggerStatus({
        ...DEFAULT_MATCH_RECORDING_STATUS,
        config: {...DEFAULT_MATCH_RECORDING_CONFIG, trigger_mode: 'off'},
      }).label,
    ).toBe('MANUAL ONLY');
    expect(
      formatMatchTriggerStatus({
        ...DEFAULT_MATCH_RECORDING_STATUS,
        active: true,
        active_match_label: '2026onwin Q42',
        grace_remaining_s: 8,
      }),
    ).toMatchObject({label: 'RECORDING', severity: 'fault'});

    expect(formatFmsBadge(DEFAULT_FMS_STATE).label).toBe('FMS OFFLINE');
    expect(
      formatFmsBadge({...DEFAULT_FMS_STATE, connected: true, e_stopped: true}).label,
    ).toBe('FMS E-STOP');
    expect(
      formatFmsBadge({
        ...DEFAULT_FMS_STATE,
        connected: true,
        fms_attached: true,
        enabled: true,
        autonomous: true,
      }).label,
    ).toBe('FMS · AUTO');
    expect(
      formatFmsBadge({
        ...DEFAULT_FMS_STATE,
        connected: true,
        fms_attached: true,
        enabled: true,
        autonomous: false,
      }).label,
    ).toBe('FMS · TELEOP');
    expect(
      formatFmsBadge({...DEFAULT_FMS_STATE, connected: true, fms_attached: true}).label,
    ).toBe('FMS ATTACHED');
  });

  it('validates MatchRecordingConfig drafts fail-closed on every bound', () => {
    expect(validateMatchRecordingConfigDraft(DEFAULT_MATCH_RECORDING_CONFIG)).toEqual({
      valid: true,
      error: null,
    });

    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        target_fps: 2,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        bitrate_kbps: 20000,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        max_dimension_px: 1280.5,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        stop_grace_s: 90,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        max_duration_s: 10,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        fragment_interval_s: 0.1,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        max_disk_bytes: MATCH_REC_MIN_DISK_BYTES - 1,
      }).valid,
    ).toBe(false);
    expect(
      validateMatchRecordingConfigDraft({
        ...DEFAULT_MATCH_RECORDING_CONFIG,
        max_disk_bytes: MATCH_REC_MAX_DISK_BYTES + 1,
      }).valid,
    ).toBe(false);
  });

  it('re-fetches telemetry on recording->complete transition and growing counts without looping on truncated recovered files', () => {
    const recAtZero = {
      match_id: 'm1',
      status: 'recording' as const,
      has_telemetry: true,
      telemetry_samples: 0,
    };
    // Initial fetch when uncached
    expect(shouldFetchMatchTelemetry(recAtZero, undefined)).toBe(true);

    // Cached empty at t=0 during recording -> no redundant fetch while still at 0
    const emptyRecCache = {
      samples: [],
      status: 'recording' as const,
      fetchedForManifestCount: 0,
    };
    expect(shouldFetchMatchTelemetry(recAtZero, emptyRecCache)).toBe(false);

    // Manifest grows while still recording -> re-fetch
    expect(
      shouldFetchMatchTelemetry({...recAtZero, telemetry_samples: 25}, emptyRecCache),
    ).toBe(true);

    // Match finalizes ('recording' -> 'complete') -> MUST re-fetch even if manifest count stayed 0
    expect(
      shouldFetchMatchTelemetry(
        {match_id: 'm1', status: 'complete', has_telemetry: true, telemetry_samples: 0},
        emptyRecCache,
      ),
    ).toBe(true);
    expect(
      shouldFetchMatchTelemetry(
        {match_id: 'm1', status: 'complete', has_telemetry: true, telemetry_samples: 120},
        emptyRecCache,
      ),
    ).toBe(true);

    // Once fetched as 'complete' with all samples -> settled (no re-fetch)
    const completeCache = {
      samples: [makeSample(0), makeSample(1)],
      status: 'complete' as const,
      fetchedForManifestCount: 2,
    };
    expect(
      shouldFetchMatchTelemetry(
        {match_id: 'm1', status: 'complete', has_telemetry: true, telemetry_samples: 2},
        completeCache,
      ),
    ).toBe(false);

    // Truncated final line on recovered match (manifest says 3, JSONL parsed 2) -> settled (no infinite loop!)
    const recoveredCache = {
      samples: [makeSample(0), makeSample(1)],
      status: 'recovered' as const,
      fetchedForManifestCount: 3,
    };
    expect(
      shouldFetchMatchTelemetry(
        {match_id: 'm1', status: 'recovered', has_telemetry: true, telemetry_samples: 3},
        recoveredCache,
      ),
    ).toBe(false);

    // No telemetry flag -> never fetches
    expect(
      shouldFetchMatchTelemetry(
        {match_id: 'm2', status: 'complete', has_telemetry: false, telemetry_samples: 0},
        undefined,
      ),
    ).toBe(false);

    // Status-aware video element key changes on recording -> complete transition
    const recKey = buildMatchVideoElementKey('m1', 'recording', 'cam-front');
    const doneKey = buildMatchVideoElementKey('m1', 'complete', 'cam-front');
    expect(recKey).toBe('m1:recording:cam-front');
    expect(doneKey).toBe('m1:complete:cam-front');
    expect(recKey).not.toBe(doneKey);
  });

  it('finds nearest overlay frame within tolerance, computes contained video rects, and guards overlay re-fetch transitions', () => {
    const mkFrame = (tS: number) => ({
      t_s: tS,
      width: 1280,
      height: 720,
      pose_trust: 'multi_tag',
      high_ambiguity_warning: false,
      tags: [],
      objects: [],
    });
    const frames = [mkFrame(1.0), mkFrame(1.1), mkFrame(5.0)];
    expect(findOverlayFrameAtTime([], 1.0)).toBeNull();
    expect(findOverlayFrameAtTime(frames, Number.NaN)).toBeNull();
    expect(findOverlayFrameAtTime(frames, 0.5)).toBeNull(); // > 0.25s before first
    expect(findOverlayFrameAtTime(frames, 0.85)?.t_s).toBe(1.0); // within 0.25s
    expect(findOverlayFrameAtTime(frames, 1.08)?.t_s).toBe(1.1); // closer to 1.1 than 1.0
    expect(findOverlayFrameAtTime(frames, 3.0)).toBeNull(); // gap > 0.25s clears stale quads
    expect(findOverlayFrameAtTime(frames, 5.2)?.t_s).toBe(5.0);
    expect(findOverlayFrameAtTime(frames, 5.4)).toBeNull();

    // Exact 16:9 fit, 4:3 pillarbox inside 16:9, and 21:9 letterbox inside 16:9
    expect(computeContainedVideoRect(640, 360, 1280, 720)).toEqual({
      x: 0,
      y: 0,
      w: 640,
      h: 360,
    });
    expect(computeContainedVideoRect(800, 450, 640, 480)).toEqual({
      x: 100,
      y: 0,
      w: 600,
      h: 450,
    });
    const letterbox = computeContainedVideoRect(800, 450, 1600, 450);
    expect(letterbox.x).toBe(0);
    expect(letterbox.w).toBe(800);
    expect(letterbox.h).toBe(225);
    expect(letterbox.y).toBe(112.5);
    expect(computeContainedVideoRect(0, 0, 1280, 720)).toEqual({x: 0, y: 0, w: 0, h: 0});

    // Status-aware overlay re-fetch semantics (recording -> complete, no loop on recovered truncation)
    const recEmptyCache = {
      cameras: {},
      status: 'recording' as const,
      fetchedForManifestCount: 0,
      cachedFrameCount: 0,
    };
    expect(
      shouldFetchMatchOverlays(
        {match_id: 'm1', status: 'complete', has_overlays: true, overlay_frames: 90},
        recEmptyCache,
      ),
    ).toBe(true);
    expect(
      shouldFetchMatchOverlays(
        {match_id: 'm1', status: 'complete', has_overlays: false, overlay_frames: 0},
        undefined,
      ),
    ).toBe(false);
    expect(
      shouldFetchMatchOverlays(
        {match_id: 'm1', status: 'recovered', has_overlays: true, overlay_frames: 10},
        {
          cameras: {c0: [mkFrame(0), mkFrame(1)]},
          status: 'recovered',
          fetchedForManifestCount: 10,
          cachedFrameCount: 2,
        },
      ),
    ).toBe(false);
  });

  it('recognizes camera_quarantined in MATCH_EVENT_DESCRIPTORS and timeline event markers', () => {
    const desc = MATCH_EVENT_DESCRIPTORS.find((d) => d.kind === 'camera_quarantined');
    expect(desc).toEqual({
      kind: 'camera_quarantined',
      label: 'Camera Quarantined',
      shortLabel: 'Quarantined',
      severity: 'fault',
    });

    const markers = extractEventMarkers(
      [
        makeSample(1.0, {}),
        {...makeSample(5.0, {}), events: ['camera_quarantined']},
        makeSample(10.0, {}),
      ],
      10.0,
    );
    expect(markers).toHaveLength(1);
    expect(markers[0]).toMatchObject({
      tS: 5.0,
      event: 'camera_quarantined',
      label: 'Camera Quarantined',
      severity: 'fault',
    });
  });
});
