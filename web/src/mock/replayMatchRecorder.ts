import {TransportError} from '../protocol/visionClient';
import {
  DEFAULT_FMS_STATE,
  DEFAULT_MATCH_RECORDING_CONFIG,
  MATCH_REC_MAX_BITRATE_KBPS,
  MATCH_REC_MAX_DIMENSION_PX,
  MATCH_REC_MAX_DISK_BYTES,
  MATCH_REC_MAX_FRAGMENT_INTERVAL_S,
  MATCH_REC_MAX_MAX_DURATION_S,
  MATCH_REC_MAX_STOP_GRACE_S,
  MATCH_REC_MAX_TARGET_FPS,
  MATCH_REC_MIN_BITRATE_KBPS,
  MATCH_REC_MIN_DIMENSION_PX,
  MATCH_REC_MIN_DISK_BYTES,
  MATCH_REC_MIN_FRAGMENT_INTERVAL_S,
  MATCH_REC_MIN_MAX_DURATION_S,
  MATCH_REC_MIN_STOP_GRACE_S,
  MATCH_REC_MIN_TARGET_FPS,
  type FmsState,
  type MatchManifest,
  type MatchRecordingConfig,
  type MatchRecordingConfigPatch,
  type MatchRecordingTriggerMode,
  type MatchTelemetrySample,
} from '../types';

const HTTP_STATUS_BAD_REQUEST = 400;
const SAMPLE_MATCH_DURATION_S = 150;
const SAMPLE_AUTO_END_S = 15;
const SAMPLE_GAP_END_S = 18;
const SAMPLE_STEP_S = 1.0;
const SAMPLE_RECOVERED_DURATION_S = 84;
const SAMPLE_TRACK_BYTES_PER_S = 312_500; // ~2500 kbps

function badMatchConfig(msg: string): never {
  throw new TransportError(HTTP_STATUS_BAD_REQUEST, msg, false);
}

function requireBoundedNumber(
  value: unknown,
  field: string,
  min: number,
  max: number,
): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    badMatchConfig(`match_recording.${field} must be a finite number.`);
  }
  if (value < min || value > max) {
    badMatchConfig(`match_recording.${field} must be within [${min}, ${max}].`);
  }
  return value;
}

const VALID_TRIGGER_MODES = new Set<MatchRecordingTriggerMode>([
  'off',
  'fms_match',
  'fms_attached',
  'any_enabled',
]);

/**
 * Validates and merges a partial MatchRecordingConfig patch with strict
 * fail-closed bounds parity matching core/persistence.cc.
 */
export function validateAndApplyReplayMatchConfig(
  current: MatchRecordingConfig,
  patch: MatchRecordingConfigPatch,
): MatchRecordingConfig {
  const next: MatchRecordingConfig = {...current};
  if (patch.trigger_mode !== undefined) {
    if (
      typeof patch.trigger_mode !== 'string' ||
      !VALID_TRIGGER_MODES.has(patch.trigger_mode as MatchRecordingTriggerMode)
    ) {
      badMatchConfig(
        `Unsupported match_recording.trigger_mode "${String(patch.trigger_mode)}".`,
      );
    }
    next.trigger_mode = patch.trigger_mode as MatchRecordingTriggerMode;
  }
  if (patch.target_fps !== undefined) {
    next.target_fps = requireBoundedNumber(
      patch.target_fps,
      'target_fps',
      MATCH_REC_MIN_TARGET_FPS,
      MATCH_REC_MAX_TARGET_FPS,
    );
  }
  if (patch.bitrate_kbps !== undefined) {
    next.bitrate_kbps = Math.round(
      requireBoundedNumber(
        patch.bitrate_kbps,
        'bitrate_kbps',
        MATCH_REC_MIN_BITRATE_KBPS,
        MATCH_REC_MAX_BITRATE_KBPS,
      ),
    );
  }
  if (patch.max_dimension_px !== undefined) {
    const dim = requireBoundedNumber(
      patch.max_dimension_px,
      'max_dimension_px',
      MATCH_REC_MIN_DIMENSION_PX,
      MATCH_REC_MAX_DIMENSION_PX,
    );
    if (!Number.isInteger(dim)) {
      badMatchConfig('match_recording.max_dimension_px must be an integer.');
    }
    next.max_dimension_px = dim;
  }
  if (patch.stop_grace_s !== undefined) {
    next.stop_grace_s = requireBoundedNumber(
      patch.stop_grace_s,
      'stop_grace_s',
      MATCH_REC_MIN_STOP_GRACE_S,
      MATCH_REC_MAX_STOP_GRACE_S,
    );
  }
  if (patch.max_duration_s !== undefined) {
    next.max_duration_s = requireBoundedNumber(
      patch.max_duration_s,
      'max_duration_s',
      MATCH_REC_MIN_MAX_DURATION_S,
      MATCH_REC_MAX_MAX_DURATION_S,
    );
  }
  if (patch.fragment_interval_s !== undefined) {
    next.fragment_interval_s = requireBoundedNumber(
      patch.fragment_interval_s,
      'fragment_interval_s',
      MATCH_REC_MIN_FRAGMENT_INTERVAL_S,
      MATCH_REC_MAX_FRAGMENT_INTERVAL_S,
    );
  }
  if (patch.max_disk_bytes !== undefined) {
    next.max_disk_bytes = Math.round(
      requireBoundedNumber(
        patch.max_disk_bytes,
        'max_disk_bytes',
        MATCH_REC_MIN_DISK_BYTES,
        MATCH_REC_MAX_DISK_BYTES,
      ),
    );
  }
  if (patch.record_telemetry !== undefined) {
    if (typeof patch.record_telemetry !== 'boolean') {
      badMatchConfig('match_recording.record_telemetry must be a boolean.');
    }
    next.record_telemetry = patch.record_telemetry;
  }
  return next;
}

function buildSyntheticMatchTelemetry(durationS: number): {
  samples: MatchTelemetrySample[];
  counts: {
    high_ambiguity: number;
    single_tag_rejected: number;
    disagreement: number;
    pose_lost: number;
  };
} {
  const samples: MatchTelemetrySample[] = [];
  const counts = {
    high_ambiguity: 0,
    single_tag_rejected: 0,
    disagreement: 0,
    pose_lost: 0,
  };

  for (let t = 0; t <= durationS; t += SAMPLE_STEP_S) {
    const isAuto = t <= SAMPLE_AUTO_END_S;
    const isGap = t > SAMPLE_AUTO_END_S && t < SAMPLE_GAP_END_S;
    const enabled = !isGap;

    const events: string[] = [];
    const isHighAmb = t === 26 || t === 74;
    const isSingleRej = t === 48;
    const isDisagree = t === 92;
    const isPoseLost = t === 118;

    if (isHighAmb) {
      events.push('high_ambiguity');
      counts.high_ambiguity += 1;
    }
    if (isSingleRej) {
      events.push('single_tag_rejected');
      counts.single_tag_rejected += 1;
    }
    if (isDisagree) {
      events.push('disagreement');
      counts.disagreement += 1;
    }
    if (isPoseLost) {
      events.push('pose_lost');
      counts.pose_lost += 1;
    }

    const xM = Number((-5.8 + 4.4 * Math.sin(t * 0.08)).toFixed(3));
    const yM = Number((1.6 * Math.cos(t * 0.11)).toFixed(3));
    const yawDeg = Number(((Math.sin(t * 0.09) * 145)).toFixed(1));

    samples.push({
      t_s: t,
      fms: {
        enabled,
        autonomous: isAuto,
        fms_attached: true,
        e_stopped: false,
      },
      fusion: {
        valid: !isPoseLost,
        x_m: isPoseLost ? 0 : xM,
        y_m: isPoseLost ? 0 : yM,
        yaw_deg: isPoseLost ? 0 : yawDeg,
        tag_count: isPoseLost ? 0 : isSingleRej ? 1 : 3,
        max_disagreement_m: isDisagree ? 0.42 : 0.04,
        disagreement_alert: isDisagree,
        contributing_cameras: isPoseLost
          ? []
          : isSingleRej
            ? ['rear-right']
            : ['front-left', 'rear-right'],
      },
      cameras: [
        {
          key: 'usb-port-1-front',
          name: 'front-left',
          valid: !isPoseLost && !isSingleRej,
          pose_trust: isPoseLost
            ? 'invalid'
            : isSingleRej
              ? 'single_tag_rejected'
              : isHighAmb
                ? 'high_ambiguity'
                : 'multi_tag',
          tag_count: isPoseLost ? 0 : isSingleRej || isHighAmb ? 1 : 2,
          tag_ids: isPoseLost ? [] : isSingleRej ? [7] : isHighAmb ? [8] : [7, 8],
          ambiguity: isHighAmb ? 0.31 : isSingleRej ? 0.09 : 0.04,
          reproj_error_px: 0.29,
          fps: 60,
          high_ambiguity_warning: isHighAmb,
        },
        {
          key: 'usb-port-2-rear',
          name: 'rear-right',
          valid: !isPoseLost,
          pose_trust: isPoseLost ? 'invalid' : 'multi_tag',
          tag_count: isPoseLost ? 0 : 2,
          tag_ids: isPoseLost ? [] : [10, 11],
          ambiguity: 0.03,
          reproj_error_px: 0.31,
          fps: 60,
          high_ambiguity_warning: false,
        },
      ],
      events,
    });
  }

  return {samples, counts};
}

export function buildSampleReplayMatchArchive(): {
  matches: MatchManifest[];
  telemetryById: Map<string, MatchTelemetrySample[]>;
} {
  const q42Id = '2026-03-14_142205_2026onwin_q42';
  const q42Tele = buildSyntheticMatchTelemetry(SAMPLE_MATCH_DURATION_S);
  const q42TrackBytes = SAMPLE_MATCH_DURATION_S * SAMPLE_TRACK_BYTES_PER_S;
  const q42Fms: FmsState = {
    ...DEFAULT_FMS_STATE,
    connected: true,
    control_word: 0x31,
    enabled: true,
    fms_attached: true,
    ds_attached: true,
    event_name: '2026onwin',
    match_type: 2,
    match_type_label: 'Qualification',
    match_number: 42,
    replay_number: 0,
    is_red_alliance: false,
    match_label: '2026onwin Q42',
  };

  const q42: MatchManifest = {
    match_id: q42Id,
    label: '2026onwin Q42',
    status: 'complete',
    trigger_reason: 'fms_match',
    started_utc: '2026-03-14T14:22:05Z',
    ended_utc: '2026-03-14T14:24:35Z',
    duration_s: SAMPLE_MATCH_DURATION_S,
    total_bytes: q42TrackBytes * 2,
    target_fps: DEFAULT_MATCH_RECORDING_CONFIG.target_fps,
    bitrate_kbps: DEFAULT_MATCH_RECORDING_CONFIG.bitrate_kbps,
    fragment_interval_s: DEFAULT_MATCH_RECORDING_CONFIG.fragment_interval_s,
    fms: q42Fms,
    has_telemetry: true,
    telemetry_samples: q42Tele.samples.length,
    event_counts: q42Tele.counts,
    tracks: [
      {
        camera_key: 'usb-port-1-front',
        camera_name: 'front-left',
        filename: 'front-left.mp4',
        video_url: '',
        width: 1280,
        height: 720,
        fps: 30,
        frames_written: SAMPLE_MATCH_DURATION_S * 30,
        frames_dropped: 0,
        bytes_written: q42TrackBytes,
        codec: 'replay_synthetic',
        mime_type: 'video/mp4',
        playable_in_browser: false,
      },
      {
        camera_key: 'usb-port-2-rear',
        camera_name: 'rear-right',
        filename: 'rear-right.mp4',
        video_url: '',
        width: 1280,
        height: 720,
        fps: 30,
        frames_written: SAMPLE_MATCH_DURATION_S * 30,
        frames_dropped: 0,
        bytes_written: q42TrackBytes,
        codec: 'replay_synthetic',
        mime_type: 'video/mp4',
        playable_in_browser: false,
      },
    ],
  };

  const q38Id = '2026-03-14_135012_2026onwin_q38';
  const q38Tele = buildSyntheticMatchTelemetry(SAMPLE_RECOVERED_DURATION_S);
  const q38TrackBytes = SAMPLE_RECOVERED_DURATION_S * SAMPLE_TRACK_BYTES_PER_S;
  const q38: MatchManifest = {
    match_id: q38Id,
    label: '2026onwin Q38',
    status: 'recovered',
    trigger_reason: 'fms_match',
    started_utc: '2026-03-14T13:50:12Z',
    ended_utc: '',
    duration_s: SAMPLE_RECOVERED_DURATION_S,
    total_bytes: q38TrackBytes * 2,
    target_fps: DEFAULT_MATCH_RECORDING_CONFIG.target_fps,
    bitrate_kbps: DEFAULT_MATCH_RECORDING_CONFIG.bitrate_kbps,
    fragment_interval_s: DEFAULT_MATCH_RECORDING_CONFIG.fragment_interval_s,
    fms: {
      ...q42Fms,
      match_number: 38,
      match_label: '2026onwin Q38',
    },
    has_telemetry: true,
    telemetry_samples: q38Tele.samples.length,
    event_counts: q38Tele.counts,
    tracks: [
      {
        camera_key: 'usb-port-1-front',
        camera_name: 'front-left',
        filename: 'front-left.mp4',
        video_url: '',
        width: 1280,
        height: 720,
        fps: 30,
        frames_written: SAMPLE_RECOVERED_DURATION_S * 30,
        frames_dropped: 0,
        bytes_written: q38TrackBytes,
        codec: 'replay_synthetic',
        mime_type: 'video/mp4',
        playable_in_browser: false,
      },
      {
        camera_key: 'usb-port-2-rear',
        camera_name: 'rear-right',
        filename: 'rear-right.mp4',
        video_url: '',
        width: 1280,
        height: 720,
        fps: 30,
        frames_written: SAMPLE_RECOVERED_DURATION_S * 30,
        frames_dropped: 0,
        bytes_written: q38TrackBytes,
        codec: 'replay_synthetic',
        mime_type: 'video/mp4',
        playable_in_browser: false,
      },
    ],
  };

  const telemetryById = new Map<string, MatchTelemetrySample[]>();
  telemetryById.set(q42Id, q42Tele.samples);
  telemetryById.set(q38Id, q38Tele.samples);

  return {
    matches: [q42, q38],
    telemetryById,
  };
}
