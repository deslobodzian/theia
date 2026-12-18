import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {ReplayVisionTransport} from '../mock/replayTransport';
import {LiveVisionTransport} from '../protocol/visionClient';
import {createVisionStore} from '../store/visionStore';
import {
  DEFAULT_FMS_STATE,
  DEFAULT_MATCH_RECORDING_CONFIG,
  DEFAULT_MATCH_RECORDING_STATUS,
  type MatchManifest,
  type MatchTelemetrySample,
} from '../types';
import {MatchPlaybackView} from './MatchPlaybackView';
import {RecordingsView} from './RecordingsView';
import {computeRecordingsTabSummary, TrustSafetyHeader} from './TrustSafetyHeader';

function makePlayableMatch(overrides: Partial<MatchManifest> = {}): MatchManifest {
  return {
    match_id: '2026-03-14_142205_2026onwin_q42',
    label: '2026onwin Q42',
    status: 'complete',
    trigger_reason: 'fms_match',
    started_utc: '2026-03-14T14:22:05Z',
    ended_utc: '2026-03-14T14:24:35Z',
    duration_s: 150,
    total_bytes: 93_750_000,
    target_fps: 30,
    bitrate_kbps: 2500,
    fragment_interval_s: 2.0,
    fms: {
      ...DEFAULT_FMS_STATE,
      connected: true,
      fms_attached: true,
      enabled: true,
      event_name: '2026onwin',
      match_type: 2,
      match_type_label: 'Qualification',
      match_number: 42,
      match_label: '2026onwin Q42',
    },
    has_telemetry: true,
    telemetry_samples: 2,
    event_counts: {
      high_ambiguity: 2,
      single_tag_rejected: 1,
      disagreement: 1,
      pose_lost: 1,
    },
    tracks: [
      {
        camera_key: 'cam-front',
        camera_name: 'front-left',
        filename: 'front-left.mp4',
        video_url: '/api/matches/2026-03-14_142205_2026onwin_q42/video/front-left.mp4',
        width: 1280,
        height: 720,
        fps: 30,
        frames_written: 4500,
        frames_dropped: 0,
        bytes_written: 46_875_000,
        codec: 'h264_fmp4',
        mime_type: 'video/mp4',
        playable_in_browser: true,
      },
      {
        camera_key: 'cam-rear',
        camera_name: 'rear-right',
        filename: 'rear-right.mp4',
        video_url: '/api/matches/2026-03-14_142205_2026onwin_q42/video/rear-right.mp4',
        width: 1280,
        height: 720,
        fps: 30,
        frames_written: 4500,
        frames_dropped: 0,
        bytes_written: 46_875_000,
        codec: 'h264_fmp4',
        mime_type: 'video/mp4',
        playable_in_browser: true,
      },
    ],
    ...overrides,
  };
}

const SAMPLE_TELEMETRY: MatchTelemetrySample[] = [
  {
    t_s: 0,
    fms: {enabled: true, autonomous: true, fms_attached: true, e_stopped: false},
    fusion: {
      valid: true,
      x_m: -4.25,
      y_m: 1.15,
      yaw_deg: 12.5,
      tag_count: 3,
      max_disagreement_m: 0.04,
      disagreement_alert: false,
      contributing_cameras: ['front-left', 'rear-right'],
    },
    cameras: [
      {
        key: 'cam-front',
        name: 'front-left',
        valid: true,
        pose_trust: 'multi_tag',
        tag_count: 2,
        tag_ids: [7, 8],
        ambiguity: 0.04,
        reproj_error_px: 0.28,
        fps: 60,
        high_ambiguity_warning: false,
      },
    ],
    events: ['high_ambiguity'],
  },
  {
    t_s: 20,
    fms: {enabled: true, autonomous: false, fms_attached: true, e_stopped: false},
    fusion: {
      valid: false,
      x_m: 0,
      y_m: 0,
      yaw_deg: 0,
      tag_count: 0,
      max_disagreement_m: 0,
      disagreement_alert: false,
      contributing_cameras: [],
    },
    cameras: [],
    events: ['pose_lost'],
  },
];

describe('MatchPlaybackView, RecordingsView mode switcher, and Live/Replay transport parity', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders synced multi-camera <video> grid, unified transport bar, phase/event timeline, telemetry HUD, and RECOVERED badge', () => {
    const completeMatch = makePlayableMatch();
    const recoveredMatch = makePlayableMatch({
      match_id: '2026-03-14_135012_2026onwin_q38',
      label: '2026onwin Q38',
      status: 'recovered',
      tracks: [
        {
          ...completeMatch.tracks[0],
          codec: 'portable_raw',
          playable_in_browser: false,
        },
      ],
    });

    const html = renderToStaticMarkup(
      createElement(MatchPlaybackView, {
        fms: {
          ...DEFAULT_FMS_STATE,
          connected: true,
          fms_attached: true,
          enabled: true,
          autonomous: true,
          match_label: '2026onwin Q43',
        },
        matchRecording: DEFAULT_MATCH_RECORDING_STATUS,
        disabled: false,
        initialMatches: [completeMatch, recoveredMatch],
        initialTelemetryByMatchId: {[completeMatch.match_id]: SAMPLE_TELEMETRY},
        listMatches: async () => null,
        getMatchTelemetry: async () => null,
        startMatchRecording: async () => null,
        stopMatchRecording: async () => null,
        updateMatchRecordingConfig: async () => null,
        deleteMatch: async () => true,
        getMatchVideoUrl: (u) => u,
      }),
    );

    // FMS & recorder status bar
    expect(html).toContain('ARMED');
    expect(html).toContain('FMS · AUTO');
    expect(html).toContain('Record Match');

    // Library shows both COMPLETE and RECOVERED matches
    expect(html).toContain('2026onwin Q42');
    expect(html).toContain('2026onwin Q38');
    expect(html).toContain('COMPLETE');
    expect(html).toContain('RECOVERED');

    // Synced multi-camera <video> tracks + status-aware video keys + MP4 downloads + Focus buttons
    expect(html).toContain('<video');
    expect(html).toContain('data-video-key="2026-03-14_142205_2026onwin_q42:complete:cam-front"');
    expect(html).toContain('data-video-key="2026-03-14_142205_2026onwin_q42:complete:cam-rear"');
    expect(html).toContain('/api/matches/2026-03-14_142205_2026onwin_q42/video/front-left.mp4');
    expect(html).toContain('/api/matches/2026-03-14_142205_2026onwin_q42/video/rear-right.mp4');
    expect(html).toContain('>Focus<');
    expect(html).toContain('Download Telemetry JSON');

    // Active recording uses a distinct status-aware <video> key so transitioning
    // recording -> complete forces a clean remount & full MP4 metadata reload
    const recordingMatch = makePlayableMatch({status: 'recording'});
    const recordingHtml = renderToStaticMarkup(
      createElement(MatchPlaybackView, {
        fms: DEFAULT_FMS_STATE,
        matchRecording: {
          ...DEFAULT_MATCH_RECORDING_STATUS,
          active: true,
          active_match_id: recordingMatch.match_id,
          active_match_label: recordingMatch.label,
        },
        disabled: false,
        initialMatches: [recordingMatch],
        listMatches: async () => null,
        getMatchTelemetry: async () => null,
        startMatchRecording: async () => null,
        stopMatchRecording: async () => null,
        updateMatchRecordingConfig: async () => null,
        deleteMatch: async () => true,
        getMatchVideoUrl: (u) => u,
      }),
    );
    expect(recordingHtml).toContain(
      'data-video-key="2026-03-14_142205_2026onwin_q42:recording:cam-front"',
    );

    // Unified transport controls & playback speeds
    expect(html).toContain('>-5s<');
    expect(html).toContain('>-1f<');
    expect(html).toContain('>+1f<');
    expect(html).toContain('>+5s<');
    expect(html).toContain('>0.25x<');
    expect(html).toContain('>0.5x<');
    expect(html).toContain('>1x<');
    expect(html).toContain('>2x<');

    // Phase segments, event markers, jump chips, and Playhead Telemetry HUD
    expect(html).toContain('match-phase-seg-auto');
    expect(html).toContain('match-phase-seg-teleop');
    expect(html).toContain('match-event-marker');
    expect(html).toContain('class="match-video-overlay"');
    expect(html).toContain('name="match_overlay_enabled"');
    expect(html).toContain('name="match_overlay_quads"');
    expect(html).toContain('name="match_overlay_ids"');
    expect(html).toContain('name="match_overlay_rejected"');
    expect(html).toContain('name="match_overlay_corners"');
    expect(html).toContain('name="match_overlay_objects"');
    expect(html).toContain('(-4.25, 1.15) m');
    expect(html).toContain('12.5°');
    expect(html).toContain('#7, #8');
    expect(html).toContain('MULTI-TAG');

    // Settings form uses noValidate + step="any" on float inputs
    expect(html).toContain('noValidate=""');
    for (const floatName of [
      'match_target_fps',
      'match_stop_grace_s',
      'match_max_duration_s',
      'match_fragment_interval_s',
      'match_max_disk_gib',
    ]) {
      const m = html.match(new RegExp(`<input[^>]*name="${floatName}"[^>]*>`));
      expect(m, `missing float input ${floatName}`).not.toBeNull();
      expect(m![0]).toContain('step="any"');
    }

    // Recovered match renders explicit power-cut recovery callout and non-playable fallback card
    const recoveredHtml = renderToStaticMarkup(
      createElement(MatchPlaybackView, {
        fms: DEFAULT_FMS_STATE,
        matchRecording: {
          ...DEFAULT_MATCH_RECORDING_STATUS,
          active: true,
          active_match_id: recoveredMatch.match_id,
          active_match_label: 'Live Test',
          elapsed_s: 42,
        },
        disabled: true, // Match Lock active
        initialMatches: [recoveredMatch],
        listMatches: async () => null,
        getMatchTelemetry: async () => null,
        startMatchRecording: async () => null,
        stopMatchRecording: async () => null,
        updateMatchRecordingConfig: async () => null,
        deleteMatch: async () => true,
        getMatchVideoUrl: (u) => u,
      }),
    );
    expect(recoveredHtml).toContain('Power-Cut Recovered Match Recording');
    expect(recoveredHtml).toContain('Browser video preview unavailable');
    expect(recoveredHtml).toContain('match-rec-pulse-dot');
    expect(recoveredHtml).toContain('Stop Recording');
    expect(recoveredHtml).toContain('0:42');
    // Match Lock disables Settings and Delete Match while keeping Start/Stop enabled
    expect(
      recoveredHtml.match(/<select[^>]*name="match_trigger_mode"[^>]*>/)?.[0],
    ).toContain('disabled=""');
    expect(recoveredHtml).toMatch(/<button[^>]*disabled=""[^>]*>.*Delete Match/);
    expect(recoveredHtml).toMatch(
      /<button(?![^>]*disabled)[^>]*class="[^"]*match-rec-toggle-btn[^"]*"/,
    );
  });

  it('integrates zero-shift Match Videos | Frame Snapshots mode switcher in RecordingsView', () => {
    const baseProps = {
      refreshTrigger: 0,
      recordingSummary: {
        output_dir: '/tmp/recordings',
        frames_written: 0,
        bytes_written: 0,
      },
      disabled: false,
      listRecordings: async () => [],
      onDeleteRecording: async () => true,
      getDownloadUrl: (u: string) => u,
    };

    const defaultHtml = renderToStaticMarkup(createElement(RecordingsView, baseProps));
    expect(defaultHtml).toContain('id="rec-tab-matches"');
    expect(defaultHtml).toContain('id="rec-tab-snapshots"');
    expect(defaultHtml).toContain('Match Recorder');

    const snapshotsHtml = renderToStaticMarkup(
      createElement(RecordingsView, {...baseProps, initialMode: 'snapshots'}),
    );
    expect(snapshotsHtml).toContain('Recorded Frame Snapshots');
    expect(snapshotsHtml).toContain('No saved snapshots yet.');
  });

  it('executes full Match Recorder lifecycle in ReplayVisionTransport + VisionStore with fail-closed validation and Match Lock 423', async () => {
    const replay = new ReplayVisionTransport();
    const store = createVisionStore({
      initialMode: 'replay',
      uiThrottleMs: 0,
      createReplayTransport: () => replay,
    });
    store.start();
    try {
      const snap = await replay.refreshState();
      store.applySnapshot(snap, 1000);
      expect(snap.fms?.connected).toBe(true);
      expect(snap.match_recording?.config).toEqual(DEFAULT_MATCH_RECORDING_CONFIG);

      // Pre-seeded sample archive includes both complete and recovered matches + telemetry
      const list = await store.listMatches();
      expect(list?.matches.length).toBeGreaterThanOrEqual(2);
      expect(list?.matches.some((m) => m.status === 'complete')).toBe(true);
      expect(list?.matches.some((m) => m.status === 'recovered')).toBe(true);

      const sampleTele = await store.getMatchTelemetry(list!.matches[0].match_id);
      expect(sampleTele?.samples.length).toBeGreaterThan(50);

      const sampleOverlays = await store.getMatchOverlays(list!.matches[0].match_id);
      expect(Object.keys(sampleOverlays?.cameras ?? {}).length).toBeGreaterThanOrEqual(2);
      const frontOver = sampleOverlays?.cameras['usb-port-1-front'] ?? [];
      expect(frontOver.length).toBeGreaterThan(100);
      expect(frontOver.some((f) => f.tags.some((t) => !t.valid))).toBe(true);
      expect(frontOver.some((f) => f.objects.length > 0)).toBe(true);

      // Start manual recording -> duplicate start throws 409 -> delete while active throws 409 -> stop finalizes
      const started = await store.startMatchRecording('Practice Run 7');
      expect(started?.ok).toBe(true);
      expect(started?.match?.status).toBe('recording');
      expect(store.getUiState().snapshot?.match_recording?.active).toBe(true);

      await expect(replay.startMatchRecording('Dup')).rejects.toThrow(/already active/i);
      await expect(replay.deleteMatch(started!.match!.match_id)).rejects.toThrow(/active/i);

      const stopped = await store.stopMatchRecording();
      expect(stopped?.ok).toBe(true);
      expect(stopped?.match?.status).toBe('complete');
      expect(store.getUiState().snapshot?.match_recording?.active).toBe(false);

      // Update valid config & reject invalid config fail-closed
      const updated = await store.updateMatchRecordingConfig({
        trigger_mode: 'any_enabled',
        target_fps: 24,
        bitrate_kbps: 3000,
      });
      expect(updated?.match_recording?.config.trigger_mode).toBe('any_enabled');
      expect(updated?.match_recording?.config.target_fps).toBe(24);
      await expect(
        replay.updateMatchRecordingConfig({target_fps: 999}),
      ).rejects.toThrow(/target_fps/i);

      // Delete finalized match works when unlocked, blocked under Match Lock 423
      expect(await store.deleteMatch(started!.match!.match_id)).toBe(true);

      await replay.setMatchLock(true);
      await expect(
        replay.updateMatchRecordingConfig({target_fps: 30}),
      ).rejects.toThrow(/Match Lock/i);
      await expect(replay.deleteMatch(list!.matches[0].match_id)).rejects.toThrow(
        /Match Lock/i,
      );
    } finally {
      store.stop();
    }
  });

  it('wires all /api/matches REST endpoints and video URLs in LiveVisionTransport', async () => {
    const calls: Array<{method: string; url: string; body?: string}> = [];
    const sampleMatch = makePlayableMatch();
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? 'GET';
        calls.push({method, url, body: typeof init?.body === 'string' ? init.body : undefined});
        if (url.endsWith('/api/matches') && method === 'GET') {
          return new Response(
            JSON.stringify({
              matches: [sampleMatch],
              disk_used_bytes: sampleMatch.total_bytes,
              max_disk_bytes: 10 * 1024 * 1024 * 1024,
              active_match_id: '',
            }),
            {status: 200},
          );
        }
        if (url.endsWith('/telemetry')) {
          return new Response(
            JSON.stringify({match_id: sampleMatch.match_id, samples: SAMPLE_TELEMETRY}),
            {status: 200},
          );
        }
        if (url.endsWith('/overlays')) {
          return new Response(
            JSON.stringify({
              match_id: sampleMatch.match_id,
              cameras: {
                'cam-front': [
                  {
                    t_s: 0.5,
                    width: 1280,
                    height: 720,
                    pose_trust: 'multi_tag',
                    high_ambiguity_warning: false,
                    tags: [],
                    objects: [],
                  },
                ],
              },
            }),
            {status: 200},
          );
        }
        if (url.endsWith('/api/matches/start')) {
          return new Response(
            JSON.stringify({
              ok: true,
              match: {...sampleMatch, status: 'recording'},
              match_recording: {...DEFAULT_MATCH_RECORDING_STATUS, active: true},
            }),
            {status: 200},
          );
        }
        if (url.endsWith('/api/matches/stop')) {
          return new Response(
            JSON.stringify({
              ok: true,
              match: sampleMatch,
              match_recording: {...DEFAULT_MATCH_RECORDING_STATUS, active: false},
            }),
            {status: 200},
          );
        }
        if (url.endsWith('/api/matches/config')) {
          return new Response(JSON.stringify({version: '1.0', cameras: []}), {status: 200});
        }
        if (method === 'DELETE') {
          return new Response(
            JSON.stringify({ok: true, deleted: sampleMatch.match_id}),
            {status: 200},
          );
        }
        return new Response('not found', {status: 404});
      }),
    );

    const live = new LiveVisionTransport({httpBaseUrl: 'http://10.56.87.10:5805'});
    const list = await live.listMatches();
    expect(list.matches).toHaveLength(1);
    const tele = await live.getMatchTelemetry(sampleMatch.match_id);
    expect(tele.samples).toHaveLength(2);
    const overlays = await live.getMatchOverlays(sampleMatch.match_id);
    expect(overlays.cameras['cam-front']).toHaveLength(1);
    const started = await live.startMatchRecording('Qual 42');
    expect(started.ok).toBe(true);
    const stopped = await live.stopMatchRecording();
    expect(stopped.ok).toBe(true);
    await live.updateMatchRecordingConfig({target_fps: 25});
    const del = await live.deleteMatch(sampleMatch.match_id);
    expect(del).toEqual({ok: true, deleted: sampleMatch.match_id});

    expect(
      live.getMatchVideoUrl(sampleMatch.match_id, 'front-left.mp4'),
    ).toBe(
      'http://10.56.87.10:5805/api/matches/2026-03-14_142205_2026onwin_q42/video/front-left.mp4',
    );
    expect(
      live.getMatchVideoUrl('/api/matches/m1/video/cam.mp4'),
    ).toBe('http://10.56.87.10:5805/api/matches/m1/video/cam.mp4');
    expect(calls.map((c) => `${c.method} ${c.url.replace('http://10.56.87.10:5805', '')}`)).toEqual([
      'GET /api/matches',
      `GET /api/matches/${sampleMatch.match_id}/telemetry`,
      `GET /api/matches/${sampleMatch.match_id}/overlays`,
      'POST /api/matches/start',
      'POST /api/matches/stop',
      'POST /api/matches/config',
      `DELETE /api/matches/${sampleMatch.match_id}`,
    ]);
  });

  it('computes combined Recordings nav count with tooltip & zero-shift pulsing dot in TrustSafetyHeader and sub-tab counts in RecordingsView', () => {
    const idleSummary = computeRecordingsTabSummary({
      recording: {output_dir: '/tmp', frames_written: 3, bytes_written: 100},
      match_recording: {...DEFAULT_MATCH_RECORDING_STATUS, match_count: 2, active: false},
    });
    expect(idleSummary).toEqual({
      matchCount: 2,
      snapshotCount: 3,
      totalCount: 5,
      recordingActive: false,
      tooltip: '2 match videos · 3 frame snapshots',
    });

    const activeSummary = computeRecordingsTabSummary({
      recording: {output_dir: '/tmp', frames_written: 1, bytes_written: 100},
      match_recording: {...DEFAULT_MATCH_RECORDING_STATUS, match_count: 1, active: true},
    });
    expect(activeSummary.totalCount).toBe(2);
    expect(activeSummary.recordingActive).toBe(true);
    expect(activeSummary.tooltip).toBe(
      'Recording match video · 1 match video · 1 frame snapshot',
    );

    const headerHtml = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot: {
          version: '1.0',
          gpu_available: true,
          match_lock: false,
          unsaved_changes: false,
          config_path: '/tmp/c.json',
          bandwidth_kbps: 0,
          bandwidth_cap_kbps: 4000,
          active_fault_scenario: 'none',
          active_fault_camera: null,
          system_health: {
            os_uptime_s: 1000,
            process_uptime_s: 500,
            rebooted_recently: false,
            thermal_state: 'Nominal',
            cpu_pct: 10,
            memory_mb: 120,
          },
          field: {name: '2026', length_m: 16.54, width_m: 8.07, tags: []},
          nt4: {
            enabled: true,
            connected: true,
            resolved_address: '10.56.87.2:5810',
            server_host: '',
            server_port: 5810,
            team_number: 5687,
            table_prefix: '/vision',
            publishing_active: true,
            last_publish_age_ms: 10,
            server_offset_us: 0,
            frames_published: 10,
            warning: null,
          },
          clock_sync: {
            shared_clock: true,
            clock_domain: 'Monotonic',
            spread_ms: 1,
            warning: null,
          },
          fusion: {
            valid: false,
            pose_2d: {x_m: 0, y_m: 0, yaw_rad: 0},
            pose_3d: {x_m: 0, y_m: 0, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
            x_std_m: 0,
            y_std_m: 0,
            yaw_std_rad: 0,
            contributing_cameras: [],
            contributing_camera_keys: [],
            per_camera_poses: [],
            max_disagreement_m: 0,
            max_disagreement_deg: 0,
            disagreement_threshold_m: 0.25,
            disagreement_threshold_deg: 8,
            disagreement_alert: false,
          },
          devices: [],
          recording: {output_dir: '/tmp', frames_written: 3, bytes_written: 100},
          match_recording: {...DEFAULT_MATCH_RECORDING_STATUS, match_count: 2, active: true},
          cameras: [],
        },
        connectionState: 'connected',
        transportMode: 'live',
        lastUpdateLocalMs: 1000,
        activePage: 'recordings',
        selectedCameraName: null,
        lastError: null,
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => true,
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );
    expect(headerHtml).toContain('Recordings (5)');
    expect(headerHtml).toContain('2 match videos · 3 frame snapshots');
    expect(headerHtml).toContain('class="nav-rec-dot"');

    const recHtml = renderToStaticMarkup(
      createElement(RecordingsView, {
        refreshTrigger: 0,
        recordingSummary: {output_dir: '/tmp', frames_written: 3, bytes_written: 100},
        matchRecording: {...DEFAULT_MATCH_RECORDING_STATUS, match_count: 2},
        disabled: false,
        listRecordings: async () => [],
        onDeleteRecording: async () => true,
        getDownloadUrl: (u) => u,
      }),
    );
    expect(recHtml).toContain('Match Videos (2)');
    expect(recHtml).toContain('Frame Snapshots (3)');
  });
});
