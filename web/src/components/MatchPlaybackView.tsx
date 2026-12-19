import {
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';
import {
  BYTES_PER_GIB,
  DEFAULT_FMS_STATE,
  DEFAULT_MATCH_RECORDING_STATUS,
  MATCH_REC_DEFAULT_DISK_BYTES,
  MATCH_REC_DEFAULT_TARGET_FPS,
  MATCH_REC_MAX_BITRATE_KBPS,
  MATCH_REC_MAX_DIMENSION_PX,
  MATCH_REC_MAX_DISK_GIB,
  MATCH_REC_MAX_FRAGMENT_INTERVAL_S,
  MATCH_REC_MAX_MAX_DURATION_S,
  MATCH_REC_MAX_STOP_GRACE_S,
  MATCH_REC_MAX_TARGET_FPS,
  MATCH_REC_MIN_BITRATE_KBPS,
  MATCH_REC_MIN_DIMENSION_PX,
  MATCH_REC_MIN_DISK_BYTES,
  MATCH_REC_MIN_DISK_GIB,
  MATCH_REC_MIN_FRAGMENT_INTERVAL_S,
  MATCH_REC_MIN_MAX_DURATION_S,
  MATCH_REC_MIN_STOP_GRACE_S,
  MATCH_REC_MIN_TARGET_FPS,
  type AppSnapshot,
  type FmsState,
  type MatchListResponse,
  type MatchManifest,
  type MatchOverlayFrame,
  type MatchOverlaysResponse,
  type MatchRecordingConfig,
  type MatchRecordingConfigPatch,
  type MatchRecordingStatus,
  type MatchRecordingTriggerMode,
  type MatchStartStopResponse,
  type MatchTelemetryResponse,
  type MatchTelemetrySample,
} from '../types';
import {getPoseTrustDisplay, StatusBadge} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconArchive,
  IconDownload,
  IconPause,
  IconPlay,
  IconRefresh,
  IconSettings,
  IconTrash,
} from './Icons';
import {
  DEFAULT_MATCH_OVERLAY_OPTIONS,
  renderMatchOverlayCanvas,
  type MatchOverlayOptions,
} from '../render/matchOverlayCanvas';
import {
  buildMatchVideoElementKey,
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
  MATCH_DISK_FAULT_PCT,
  MATCH_DISK_WARN_PCT,
  MATCH_EVENT_DESCRIPTORS,
  MATCH_TRIGGER_MODE_OPTIONS,
  PLAYBACK_SPEEDS,
  shouldFetchMatchOverlays,
  shouldFetchMatchTelemetry,
  TIMELINE_SKIP_SECONDS,
  validateMatchRecordingConfigDraft,
  VIDEO_SYNC_DRIFT_THRESHOLD_S,
  type MatchOverlayCacheEntry,
  type MatchTelemetryCacheEntry,
  type PlaybackSpeed,
} from './matchPlaybackHelpers';

export interface MatchPlaybackViewProps {
  fms?: FmsState;
  matchRecording?: MatchRecordingStatus;
  /** True when Match Lock is active (gates Settings & Delete; manual Start/Stop remains usable). */
  disabled: boolean;
  /** Optional initial match list (helpful for deterministic SSR/tests). */
  initialMatches?: MatchManifest[];
  /** Optional initial telemetry map keyed by match_id (helpful for deterministic SSR/tests). */
  initialTelemetryByMatchId?: Record<string, MatchTelemetrySample[]>;
  /** Optional initial overlays map keyed by match_id -> camera_key (helpful for SSR/tests). */
  initialOverlaysByMatchId?: Record<string, Record<string, MatchOverlayFrame[]>>;
  listMatches: () => Promise<MatchListResponse | null>;
  getMatchTelemetry: (matchId: string) => Promise<MatchTelemetryResponse | null>;
  getMatchOverlays?: (matchId: string) => Promise<MatchOverlaysResponse | null>;
  startMatchRecording: (label?: string) => Promise<MatchStartStopResponse | null>;
  stopMatchRecording: () => Promise<MatchStartStopResponse | null>;
  updateMatchRecordingConfig: (
    patch: MatchRecordingConfigPatch,
  ) => Promise<AppSnapshot | null>;
  deleteMatch: (matchId: string) => Promise<boolean>;
  getMatchVideoUrl: (matchIdOrUrl: string, filename?: string) => string;
  getLastError?: () => string | null;
}

const PERCENT_SCALE = 100;
const MS_PER_S = 1000;
const MAX_OVERLAY_DPR = 2;

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    cb: (now: number, metadata: {mediaTime: number}) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

function countOverlayFrames(cameras: Record<string, MatchOverlayFrame[]>): number {
  let total = 0;
  for (const frames of Object.values(cameras)) {
    total += frames.length;
  }
  return total;
}

function parseFiniteOr(raw: string, fallback: number): number {
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!target || !(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    tag === 'BUTTON' ||
    tag === 'A'
  ) {
    return true;
  }
  return Boolean(target.isContentEditable);
}

export const MatchPlaybackView = memo(function MatchPlaybackView({
  fms,
  matchRecording,
  disabled,
  initialMatches,
  initialTelemetryByMatchId,
  initialOverlaysByMatchId,
  listMatches,
  getMatchTelemetry,
  getMatchOverlays,
  startMatchRecording,
  stopMatchRecording,
  updateMatchRecordingConfig,
  deleteMatch,
  getMatchVideoUrl,
  getLastError,
}: MatchPlaybackViewProps) {
  const headingId = useId();
  const labelInputId = useId();
  const triggerModeId = useId();
  const targetFpsId = useId();
  const bitrateId = useId();
  const maxDimId = useId();
  const stopGraceId = useId();
  const maxDurId = useId();
  const fragIntervalId = useId();
  const maxDiskId = useId();
  const recTelemetryId = useId();

  const liveFms = fms ?? DEFAULT_FMS_STATE;
  const liveStatus = matchRecording ?? DEFAULT_MATCH_RECORDING_STATUS;

  const [matches, setMatches] = useState<MatchManifest[]>(() => initialMatches ?? []);
  const [diskUsedBytes, setDiskUsedBytes] = useState<number>(liveStatus.disk_used_bytes);
  const [maxDiskBytes, setMaxDiskBytes] = useState<number>(liveStatus.config.max_disk_bytes);
  const [selectedMatchId, setSelectedMatchId] = useState<string>(
    () => initialMatches?.[0]?.match_id ?? '',
  );
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState<string | null>(null);

  const [manualLabel, setManualLabel] = useState('');
  const [recActionBusy, setRecActionBusy] = useState(false);
  const [recFeedback, setRecFeedback] = useState<{
    tone: 'neutral' | 'ok' | 'fault';
    text: string;
  } | null>(null);

  // Settings draft state
  const [configDraft, setConfigDraft] = useState<MatchRecordingConfig>(() => ({
    ...liveStatus.config,
  }));
  const [configDirty, setConfigDirty] = useState(false);
  const [configBusy, setConfigBusy] = useState(false);
  const [configFeedback, setConfigFeedback] = useState<{
    tone: 'neutral' | 'ok' | 'fault';
    text: string;
  } | null>(null);

  // Telemetry & deletion state for selected match
  const [telemetryCache, setTelemetryCache] = useState<
    Record<string, MatchTelemetryCacheEntry>
  >(() => {
    const init: Record<string, MatchTelemetryCacheEntry> = {};
    if (initialTelemetryByMatchId) {
      for (const [id, samples] of Object.entries(initialTelemetryByMatchId)) {
        const m = initialMatches?.find((x) => x.match_id === id);
        init[id] = {
          samples,
          status: m?.status ?? 'complete',
          fetchedForManifestCount: Math.max(samples.length, m?.telemetry_samples ?? 0),
        };
      }
    }
    return init;
  });
  const [loadingTelemetry, setLoadingTelemetry] = useState(false);
  const [overlayCache, setOverlayCache] = useState<
    Record<string, MatchOverlayCacheEntry>
  >(() => {
    const init: Record<string, MatchOverlayCacheEntry> = {};
    if (initialOverlaysByMatchId) {
      for (const [id, cameras] of Object.entries(initialOverlaysByMatchId)) {
        const m = initialMatches?.find((x) => x.match_id === id);
        const frameCount = countOverlayFrames(cameras);
        init[id] = {
          cameras,
          status: m?.status ?? 'complete',
          fetchedForManifestCount: Math.max(frameCount, m?.overlay_frames ?? 0),
          cachedFrameCount: frameCount,
        };
      }
    }
    return init;
  });
  const [loadingOverlays, setLoadingOverlays] = useState(false);
  const [overlayOpts, setOverlayOpts] = useState<MatchOverlayOptions>(() => ({
    ...DEFAULT_MATCH_OVERLAY_OPTIONS,
  }));
  const [deletingMatchId, setDeletingMatchId] = useState<string | null>(null);

  // Synchronized multi-camera playback state
  const [focusedCameraKey, setFocusedCameraKey] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [playheadS, setPlayheadS] = useState(0);
  const [videoDurationS, setVideoDurationS] = useState(0);

  const videoRefs = useRef<Map<string, HTMLVideoElement>>(new Map());
  const overlayCanvasRefs = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const overlayOptsRef = useRef<MatchOverlayOptions>(overlayOpts);
  overlayOptsRef.current = overlayOpts;
  const playingRef = useRef(false);
  playingRef.current = playing;
  const speedRef = useRef<PlaybackSpeed>(1);
  speedRef.current = playbackSpeed;
  const playheadRef = useRef(0);
  playheadRef.current = playheadS;

  // Keep disk meters synced with live server status when list hasn't overridden them.
  useEffect(() => {
    setDiskUsedBytes(liveStatus.disk_used_bytes);
    setMaxDiskBytes(liveStatus.config.max_disk_bytes);
  }, [liveStatus.disk_used_bytes, liveStatus.config.max_disk_bytes]);

  // Sync settings draft from server when clean.
  const serverConfigJson = JSON.stringify(liveStatus.config);
  useEffect(() => {
    if (!configDirty) {
      setConfigDraft({...liveStatus.config});
    }
  }, [serverConfigJson, configDirty]);

  const loadMatchList = useCallback(
    async (preferMatchId?: string) => {
      setLoadingList(true);
      setListError(null);
      try {
        const res = await listMatches();
        if (!res) {
          setListError(getLastError?.() || 'Failed to load recorded matches.');
          return;
        }
        setMatches(res.matches);
        setDiskUsedBytes(res.disk_used_bytes);
        setMaxDiskBytes(res.max_disk_bytes);
        setSelectedMatchId((prev) => {
          if (preferMatchId && res.matches.some((m) => m.match_id === preferMatchId)) {
            return preferMatchId;
          }
          if (prev && res.matches.some((m) => m.match_id === prev)) {
            return prev;
          }
          return res.matches[0]?.match_id ?? '';
        });
      } catch (err) {
        setListError(err instanceof Error ? err.message : 'Failed to load matches.');
      } finally {
        setLoadingList(false);
      }
    },
    [listMatches, getLastError],
  );

  // Initial load + automatic refresh when active status, match count, or active match ID changes.
  useEffect(() => {
    void loadMatchList(liveStatus.active_match_id || undefined);
  }, [loadMatchList, liveStatus.active, liveStatus.match_count, liveStatus.active_match_id]);

  const selectedMatch = useMemo(
    () => matches.find((m) => m.match_id === selectedMatchId) ?? matches[0] ?? null,
    [matches, selectedMatchId],
  );

  const selectedCacheEntry = selectedMatch
    ? telemetryCache[selectedMatch.match_id]
    : undefined;
  const selectedSamples = useMemo(
    () => selectedCacheEntry?.samples ?? [],
    [selectedCacheEntry],
  );
  const selectedOverlayEntry = selectedMatch
    ? overlayCache[selectedMatch.match_id]
    : undefined;
  const selectedOverlays = useMemo(
    () => selectedOverlayEntry?.cameras ?? {},
    [selectedOverlayEntry],
  );
  const selectedOverlaysRef = useRef<Record<string, MatchOverlayFrame[]>>(selectedOverlays);
  selectedOverlaysRef.current = selectedOverlays;
  const hasAnyLoadedOverlays = useMemo(
    () => Object.values(selectedOverlays).some((frames) => frames.length > 0),
    [selectedOverlays],
  );

  // Fetch (or re-fetch) telemetry whenever selecting a match, finalizing from
  // 'recording' -> 'complete'/'recovered', or receiving newer manifest sample counts.
  useEffect(() => {
    if (!selectedMatch || !shouldFetchMatchTelemetry(selectedMatch, selectedCacheEntry)) {
      return;
    }
    const targetMatchId = selectedMatch.match_id;
    const targetStatus = selectedMatch.status;
    const targetManifestCount = selectedMatch.telemetry_samples;
    let cancelled = false;
    setLoadingTelemetry(true);
    void getMatchTelemetry(targetMatchId)
      .then((res) => {
        if (cancelled || !res) return;
        setTelemetryCache((prev) => ({
          ...prev,
          [targetMatchId]: {
            samples: res.samples,
            status: targetStatus,
            fetchedForManifestCount: Math.max(targetManifestCount, res.samples.length),
          },
        }));
      })
      .finally(() => {
        if (!cancelled) setLoadingTelemetry(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    selectedMatch?.match_id,
    selectedMatch?.status,
    selectedMatch?.has_telemetry,
    selectedMatch?.telemetry_samples,
    selectedCacheEntry,
    getMatchTelemetry,
  ]);

  // Fetch (or re-fetch) frame-synced detection overlays with status-aware cache invalidation.
  useEffect(() => {
    if (
      !getMatchOverlays ||
      !selectedMatch ||
      !shouldFetchMatchOverlays(selectedMatch, selectedOverlayEntry)
    ) {
      return;
    }
    const targetMatchId = selectedMatch.match_id;
    const targetStatus = selectedMatch.status;
    const targetManifestCount = Math.max(0, Math.trunc(selectedMatch.overlay_frames ?? 0));
    let cancelled = false;
    setLoadingOverlays(true);
    void getMatchOverlays(targetMatchId)
      .then((res) => {
        if (cancelled || !res) return;
        const frameCount = countOverlayFrames(res.cameras);
        setOverlayCache((prev) => ({
          ...prev,
          [targetMatchId]: {
            cameras: res.cameras,
            status: targetStatus,
            fetchedForManifestCount: Math.max(targetManifestCount, frameCount),
            cachedFrameCount: frameCount,
          },
        }));
      })
      .finally(() => {
        if (!cancelled) setLoadingOverlays(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    selectedMatch?.match_id,
    selectedMatch?.status,
    selectedMatch?.has_overlays,
    selectedMatch?.overlay_frames,
    selectedOverlayEntry,
    getMatchOverlays,
  ]);

  // Reset playback state cleanly whenever switching matches or transitioning status
  // ('recording' -> 'complete' reloads finalized MP4 metadata & duration).
  useEffect(() => {
    setPlaying(false);
    setPlayheadS(0);
    setVideoDurationS(0);
    for (const vid of videoRefs.current.values()) {
      try {
        vid.pause();
        vid.currentTime = 0;
      } catch {
        // Ignore unready video element reset errors
      }
    }
  }, [selectedMatch?.match_id, selectedMatch?.status]);

  useEffect(() => {
    setFocusedCameraKey(null);
  }, [selectedMatch?.match_id]);

  const playableTracks = useMemo(
    () => (selectedMatch?.tracks ?? []).filter((t) => t.playable_in_browser),
    [selectedMatch],
  );

  const effectiveDurationS = useMemo(() => {
    const manifestDur = selectedMatch?.duration_s ?? 0;
    const telemetryDur =
      selectedSamples.length > 0 ? selectedSamples[selectedSamples.length - 1].t_s : 0;
    return Math.max(videoDurationS, manifestDur, telemetryDur);
  }, [videoDurationS, selectedMatch?.duration_s, selectedSamples]);

  const frameStepS = useMemo(
    () =>
      computeFrameStepSeconds(
        selectedMatch?.tracks[0]?.fps ??
          selectedMatch?.target_fps ??
          MATCH_REC_DEFAULT_TARGET_FPS,
      ),
    [selectedMatch],
  );

  const phaseSegments = useMemo(
    () => extractPhaseSegments(selectedSamples, effectiveDurationS),
    [selectedSamples, effectiveDurationS],
  );

  const eventMarkers = useMemo(
    () => extractEventMarkers(selectedSamples, effectiveDurationS),
    [selectedSamples, effectiveDurationS],
  );

  const currentSample = useMemo(
    () => findTelemetrySampleAtTime(selectedSamples, playheadS),
    [selectedSamples, playheadS],
  );

  const getMountedVideos = useCallback((): HTMLVideoElement[] => {
    const list: HTMLVideoElement[] = [];
    for (const track of playableTracks) {
      const el = videoRefs.current.get(track.camera_key);
      if (el) list.push(el);
    }
    return list;
  }, [playableTracks]);

  const drawTrackOverlay = useCallback((cameraKey: string, timeS: number) => {
    const canvas = overlayCanvasRefs.current.get(cameraKey);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.round(rect.width);
    const cssH = Math.round(rect.height);
    if (cssW <= 0 || cssH <= 0) return;

    const dpr = Math.min(
      MAX_OVERLAY_DPR,
      typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio)
        ? window.devicePixelRatio || 1
        : 1,
    );
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const frames = selectedOverlaysRef.current[cameraKey] ?? [];
    const matchedFrame = findOverlayFrameAtTime(frames, timeS);
    const vid = videoRefs.current.get(cameraKey);
    const naturalW = vid?.videoWidth ?? 0;
    const naturalH = vid?.videoHeight ?? 0;
    renderMatchOverlayCanvas(
      ctx,
      cssW,
      cssH,
      matchedFrame,
      overlayOptsRef.current,
      naturalW,
      naturalH,
    );
  }, []);

  const drawAllVisibleOverlays = useCallback(
    (fallbackTimeS: number) => {
      if (!selectedMatch) return;
      for (const track of selectedMatch.tracks) {
        const vid = videoRefs.current.get(track.camera_key);
        const tS =
          vid && Number.isFinite(vid.currentTime) && vid.readyState >= 1
            ? vid.currentTime
            : fallbackTimeS;
        drawTrackOverlay(track.camera_key, tS);
      }
    },
    [selectedMatch, drawTrackOverlay],
  );

  // Synced video frame callback per mounted <video> using exact decoded mediaTime,
  // with ResizeObserver + playhead/options redraw fallback.
  useEffect(() => {
    if (!selectedMatch) return;
    const cleanups: Array<() => void> = [];

    for (const track of playableTracks) {
      const vid = videoRefs.current.get(track.camera_key) as
        | VideoWithFrameCallback
        | undefined;
      if (!vid || typeof vid.requestVideoFrameCallback !== 'function') continue;
      let active = true;
      let handle = 0;
      const onFrame = (_now: number, meta: {mediaTime: number}) => {
        if (!active) return;
        drawTrackOverlay(
          track.camera_key,
          Number.isFinite(meta.mediaTime) ? meta.mediaTime : vid.currentTime,
        );
        if (typeof vid.requestVideoFrameCallback === 'function') {
          handle = vid.requestVideoFrameCallback(onFrame);
        }
      };
      handle = vid.requestVideoFrameCallback(onFrame);
      cleanups.push(() => {
        active = false;
        if (typeof vid.cancelVideoFrameCallback === 'function' && handle) {
          vid.cancelVideoFrameCallback(handle);
        }
      });
    }

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => {
        drawAllVisibleOverlays(playheadRef.current);
      });
      for (const canvas of overlayCanvasRefs.current.values()) {
        ro.observe(canvas);
      }
    }

    drawAllVisibleOverlays(playheadRef.current);

    return () => {
      for (const fn of cleanups) fn();
      ro?.disconnect();
    };
  }, [
    selectedMatch?.match_id,
    selectedMatch?.status,
    playableTracks,
    focusedCameraKey,
    selectedOverlays,
    overlayOpts,
    drawTrackOverlay,
    drawAllVisibleOverlays,
  ]);

  // Redraw overlays on scrub / virtual playback / toggle changes.
  useEffect(() => {
    drawAllVisibleOverlays(playheadS);
  }, [playheadS, overlayOpts, selectedOverlays, drawAllVisibleOverlays]);

  const seekAllVideos = useCallback(
    (nextTimeS: number) => {
      const maxDur = effectiveDurationS > 0 ? effectiveDurationS : 0;
      const clamped = Math.max(0, maxDur > 0 ? Math.min(maxDur, nextTimeS) : nextTimeS);
      setPlayheadS(clamped);
      playheadRef.current = clamped;
      for (const vid of getMountedVideos()) {
        try {
          if (Number.isFinite(vid.duration) && vid.duration > 0) {
            vid.currentTime = Math.min(vid.duration, clamped);
          } else {
            vid.currentTime = clamped;
          }
        } catch {
          // Ignore seek errors while metadata is still loading
        }
      }
    },
    [effectiveDurationS, getMountedVideos],
  );

  const applyPlaybackSpeed = useCallback(
    (nextSpeed: PlaybackSpeed) => {
      setPlaybackSpeed(nextSpeed);
      speedRef.current = nextSpeed;
      for (const vid of getMountedVideos()) {
        vid.playbackRate = nextSpeed;
      }
    },
    [getMountedVideos],
  );

  const togglePlayPause = useCallback(() => {
    if (!selectedMatch) return;
    const videos = getMountedVideos();
    if (playingRef.current) {
      for (const vid of videos) {
        try {
          vid.pause();
        } catch {
          // Ignore pause error
        }
      }
      setPlaying(false);
      return;
    }
    // If already at end, restart from 0
    if (effectiveDurationS > 0 && playheadRef.current >= effectiveDurationS - frameStepS) {
      seekAllVideos(0);
    }
    for (const vid of videos) {
      vid.playbackRate = speedRef.current;
      try {
        const maybePromise = vid.play();
        if (maybePromise && typeof maybePromise.catch === 'function') {
          maybePromise.catch(() => {
            // Browser autoplay/decode rejection handled gracefully
          });
        }
      } catch {
        // Ignore play errors in non-video test environments
      }
    }
    setPlaying(true);
  }, [selectedMatch, getMountedVideos, effectiveDurationS, frameStepS, seekAllVideos]);

  // Synchronized rAF loop: mirrors master <video> playhead + corrects secondary drift (> 80 ms),
  // or drives virtual telemetry playhead when no browser-playable MP4 tracks exist.
  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let lastLocalMs = performance.now();

    const tick = (nowMs: number) => {
      const videos = getMountedVideos();
      if (videos.length > 0) {
        const master = videos[0];
        const masterTime = Number.isFinite(master.currentTime) ? master.currentTime : 0;
        setPlayheadS(masterTime);
        playheadRef.current = masterTime;
        for (let i = 1; i < videos.length; i++) {
          const secondary = videos[i];
          if (secondary.readyState >= 2) {
            const drift = Math.abs(secondary.currentTime - masterTime);
            if (drift > VIDEO_SYNC_DRIFT_THRESHOLD_S) {
              try {
                secondary.currentTime = masterTime;
              } catch {
                // Ignore transient seek lock
              }
            }
            if (secondary.playbackRate !== speedRef.current) {
              secondary.playbackRate = speedRef.current;
            }
          }
        }
        if (master.ended) {
          setPlaying(false);
          return;
        }
      } else {
        const dtS = Math.max(0, (nowMs - lastLocalMs) / MS_PER_S) * speedRef.current;
        const nextT = playheadRef.current + dtS;
        if (effectiveDurationS > 0 && nextT >= effectiveDurationS) {
          setPlayheadS(effectiveDurationS);
          playheadRef.current = effectiveDurationS;
          setPlaying(false);
          return;
        }
        setPlayheadS(nextT);
        playheadRef.current = nextT;
      }
      lastLocalMs = nowMs;
      rafId = globalThis.requestAnimationFrame(tick);
    };

    rafId = globalThis.requestAnimationFrame(tick);
    return () => {
      globalThis.cancelAnimationFrame(rafId);
    };
  }, [playing, getMountedVideos, effectiveDurationS]);

  // Global Spacebar shortcut for play/pause when focused outside interactive inputs.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.code !== 'Space' || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      if (isEditableElement(ev.target)) return;
      if (!selectedMatch) return;
      ev.preventDefault();
      togglePlayPause();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedMatch, togglePlayPause]);

  async function handleToggleRecording() {
    if (recActionBusy) return;
    setRecActionBusy(true);
    setRecFeedback(null);
    try {
      if (liveStatus.active) {
        const stoppedId = liveStatus.active_match_id;
        const res = await stopMatchRecording();
        if (res?.ok) {
          const finalizedId = res.match?.match_id || stoppedId;
          if (finalizedId) {
            setTelemetryCache((prev) => {
              if (!(finalizedId in prev)) return prev;
              const next = {...prev};
              delete next[finalizedId];
              return next;
            });
            setOverlayCache((prev) => {
              if (!(finalizedId in prev)) return prev;
              const next = {...prev};
              delete next[finalizedId];
              return next;
            });
          }
          setRecFeedback({
            tone: 'ok',
            text: `Saved match "${res.match?.label || liveStatus.active_match_label || 'Recording'}".`,
          });
          await loadMatchList(finalizedId || undefined);
        } else {
          setRecFeedback({
            tone: 'fault',
            text: getLastError?.() || 'Failed to stop match recording.',
          });
        }
      } else {
        const res = await startMatchRecording(manualLabel.trim() || undefined);
        if (res?.ok) {
          setManualLabel('');
          setRecFeedback({
            tone: 'ok',
            text: `Recording started (${res.match?.label || res.match_recording?.active_match_label || 'Manual'}).`,
          });
          await loadMatchList(res.match?.match_id);
        } else {
          setRecFeedback({
            tone: 'fault',
            text: getLastError?.() || 'Failed to start match recording.',
          });
        }
      }
    } finally {
      setRecActionBusy(false);
    }
  }

  const configValidation = useMemo(
    () => validateMatchRecordingConfigDraft(configDraft),
    [configDraft],
  );

  async function handleApplyConfig(ev: FormEvent) {
    ev.preventDefault();
    if (disabled || configBusy) return;
    if (!configValidation.valid) {
      setConfigFeedback({
        tone: 'fault',
        text: configValidation.error || 'Invalid match recording configuration.',
      });
      return;
    }
    setConfigBusy(true);
    setConfigFeedback(null);
    try {
      const snap = await updateMatchRecordingConfig(configDraft);
      if (snap) {
        setConfigDirty(false);
        setConfigFeedback({
          tone: 'ok',
          text: 'Match recorder settings applied (save config to persist across reboot).',
        });
      } else {
        setConfigFeedback({
          tone: 'fault',
          text: getLastError?.() || 'Server rejected match recording settings.',
        });
      }
    } finally {
      setConfigBusy(false);
    }
  }

  async function handleDeleteSelectedMatch() {
    if (!selectedMatch || disabled || deletingMatchId) return;
    if (selectedMatch.status === 'recording') return;
    setDeletingMatchId(selectedMatch.match_id);
    setRecFeedback(null);
    try {
      const ok = await deleteMatch(selectedMatch.match_id);
      if (ok) {
        setTelemetryCache((prev) => {
          const next = {...prev};
          delete next[selectedMatch.match_id];
          return next;
        });
        setOverlayCache((prev) => {
          const next = {...prev};
          delete next[selectedMatch.match_id];
          return next;
        });
        setRecFeedback({
          tone: 'ok',
          text: `Deleted match "${selectedMatch.label}".`,
        });
        await loadMatchList();
      } else {
        setRecFeedback({
          tone: 'fault',
          text: getLastError?.() || 'Failed to delete match recording.',
        });
      }
    } finally {
      setDeletingMatchId(null);
    }
  }

  function handleDownloadTelemetryJson(match: MatchManifest) {
    const samples = telemetryCache[match.match_id]?.samples ?? [];
    const payload = {
      match_id: match.match_id,
      label: match.label,
      status: match.status,
      fms: match.fms,
      duration_s: match.duration_s,
      samples,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${match.match_id}_telemetry.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const triggerDisplay = formatMatchTriggerStatus(liveStatus);
  const fmsDisplay = formatFmsBadge(liveFms);
  const safeMaxDisk = Math.max(
    MATCH_REC_MIN_DISK_BYTES,
    maxDiskBytes || MATCH_REC_DEFAULT_DISK_BYTES,
  );
  const diskPct = Math.min(PERCENT_SCALE, (diskUsedBytes / safeMaxDisk) * PERCENT_SCALE);
  const diskSev =
    diskPct >= MATCH_DISK_FAULT_PCT
      ? 'fault'
      : diskPct >= MATCH_DISK_WARN_PCT
        ? 'warn'
        : 'ok';

  const visibleTracks = useMemo(() => {
    if (!selectedMatch) return [];
    if (!focusedCameraKey) return selectedMatch.tracks;
    const focused = selectedMatch.tracks.filter((t) => t.camera_key === focusedCameraKey);
    return focused.length > 0 ? focused : selectedMatch.tracks;
  }, [selectedMatch, focusedCameraKey]);

  const currentPhaseLabel = currentSample
    ? currentSample.fms.e_stopped
      ? 'E-STOP'
      : !currentSample.fms.enabled
        ? 'DISABLED'
        : currentSample.fms.autonomous
          ? 'AUTO'
          : 'TELEOP'
    : '—';

  const currentPhaseSev =
    currentPhaseLabel === 'E-STOP'
      ? 'fault'
      : currentPhaseLabel === 'AUTO'
        ? 'primary'
        : currentPhaseLabel === 'TELEOP'
          ? 'ok'
          : 'neutral';

  return (
    <div className="stack-md" aria-labelledby={headingId}>
      <h2 id={headingId} className="visually-hidden">
        FMS Match Video Recorder and Synchronized Multi-Camera Playback
      </h2>

      {/* FMS Recorder Status & Controls Bar (Zero Layout Shift) */}
      <section className="panel match-recorder-bar" aria-label="Match video recorder controls">
        <div className="match-recorder-top">
          <div className="match-recorder-pills">
            {/* Live Recorder Status Pill */}
            <div className="match-status-cell">
              <span className="kpi-focal-label">Match Recorder</span>
              <div className="match-status-row">
                <span
                  className={`badge badge-${triggerDisplay.severity} match-rec-state-pill`}
                >
                  <span className="badge-indicator" aria-hidden="true">
                    {liveStatus.active ? (
                      <span className="match-rec-pulse-dot" />
                    ) : (
                      <span className={`status-dot status-dot-${triggerDisplay.severity}`} />
                    )}
                  </span>
                  <span className="badge-label">{triggerDisplay.label}</span>
                </span>
                <span className="mono match-rec-elapsed" aria-label="Recording elapsed time">
                  {liveStatus.active ? formatMatchClock(liveStatus.elapsed_s) : '0:00'}
                </span>
              </div>
              <span className="field-hint match-status-detail" title={triggerDisplay.detail}>
                {triggerDisplay.detail}
              </span>
            </div>

            {/* Live FMS Pill */}
            <div className="match-status-cell">
              <span className="kpi-focal-label">NT4 /FMSInfo</span>
              <div className="match-status-row">
                <StatusBadge
                  severity={fmsDisplay.severity}
                  label={fmsDisplay.label}
                  className="match-fms-state-pill"
                />
              </div>
              <span className="field-hint match-status-detail" title={fmsDisplay.detail}>
                {fmsDisplay.detail}
              </span>
            </div>

            {/* Match Video Disk Budget Meter */}
            <div className="match-status-cell match-disk-cell">
              <div className="row-between">
                <span className="kpi-focal-label">Match Disk Budget</span>
                <span className="mono match-disk-readout">
                  {formatMatchBytes(diskUsedBytes)} / {formatMatchBytes(safeMaxDisk)}
                </span>
              </div>
              <div
                className="meter-track"
                role="meter"
                aria-label="Match video disk budget usage"
                aria-valuemin={0}
                aria-valuemax={safeMaxDisk}
                aria-valuenow={diskUsedBytes}
              >
                <div
                  className={`meter-fill ${
                    diskSev === 'fault'
                      ? 'meter-fill-fault'
                      : diskSev === 'warn'
                        ? 'meter-fill-warn'
                        : ''
                  }`}
                  style={{
                    inlineSize: `${diskUsedBytes > 0 ? Math.max(2, diskPct).toFixed(1) : '0.0'}%`,
                  }}
                />
              </div>
              <span className="field-hint match-status-detail">
                {matches.length} {matches.length === 1 ? 'match' : 'matches'} · FIFO auto-prunes oldest
              </span>
            </div>
          </div>

          {/* Manual Start / Stop Controls (fixed-width button so label swap never shifts) */}
          <div className="match-recorder-actions">
            <label htmlFor={labelInputId} className="visually-hidden">
              Optional manual match label
            </label>
            <input
              id={labelInputId}
              name="manual_match_label"
              type="text"
              className="field-input match-label-input"
              placeholder="Label (e.g. Practice 1)"
              value={manualLabel}
              disabled={liveStatus.active || recActionBusy}
              onChange={(e) => setManualLabel(e.target.value)}
            />
            <button
              type="button"
              className={`btn ${liveStatus.active ? 'btn-danger' : 'btn-primary'} match-rec-toggle-btn`}
              disabled={recActionBusy}
              onClick={() => void handleToggleRecording()}
            >
              {liveStatus.active ? (
                <>
                  <IconPause size={15} />
                  <span>{recActionBusy ? 'Stopping…' : 'Stop Recording'}</span>
                </>
              ) : (
                <>
                  <IconPlay size={15} />
                  <span>{recActionBusy ? 'Starting…' : 'Record Match'}</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Fixed-height status line so live feedback or recorder errors never shift controls */}
        <p
          className={`match-rec-feedback ${
            recFeedback?.tone === 'fault' || liveStatus.last_error
              ? 'text-fault'
              : recFeedback?.tone === 'ok'
                ? 'text-ok'
                : 'field-hint'
          }`}
          role="status"
          aria-live="polite"
        >
          {recFeedback?.text ||
            liveStatus.last_error ||
            `Crash-safe fMP4 (${liveStatus.encoder_backend || 'h264_fmp4'}) · flushes every ${liveStatus.config.fragment_interval_s.toFixed(1)}s to survive mid-match power loss.`}
        </p>

        {/* Collapsible Match Recorder Settings Drawer */}
        <details className="panel-disclosure match-settings-disclosure">
          <summary>
            <span className="row-wrap" style={{gap: '6px'}}>
              <IconSettings size={14} />
              <span>Match Recorder Settings</span>
            </span>
            <span className="field-hint mono" style={{marginInlineStart: 'auto'}}>
              {liveStatus.config.target_fps} fps · {liveStatus.config.bitrate_kbps} kbps ·{' '}
              {(liveStatus.config.max_disk_bytes / BYTES_PER_GIB).toFixed(1)} GiB
            </span>
          </summary>

          <form
            noValidate
            className="panel-disclosure-body stack-sm"
            onSubmit={(e) => void handleApplyConfig(e)}
          >
            <div className="grid-3">
              <div className="field-group">
                <label htmlFor={triggerModeId} className="field-label">
                  Auto-Trigger Mode
                </label>
                <select
                  id={triggerModeId}
                  name="match_trigger_mode"
                  className="field-select"
                  value={configDraft.trigger_mode}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      trigger_mode: e.target.value as MatchRecordingTriggerMode,
                    }));
                  }}
                >
                  {MATCH_TRIGGER_MODE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label htmlFor={targetFpsId} className="field-label">
                  Target FPS ({MATCH_REC_MIN_TARGET_FPS}–{MATCH_REC_MAX_TARGET_FPS})
                </label>
                <input
                  id={targetFpsId}
                  name="match_target_fps"
                  type="number"
                  min={MATCH_REC_MIN_TARGET_FPS}
                  max={MATCH_REC_MAX_TARGET_FPS}
                  step="any"
                  className="field-input field-input-mono"
                  value={configDraft.target_fps}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      target_fps: parseFiniteOr(e.target.value, prev.target_fps),
                    }));
                  }}
                />
              </div>

              <div className="field-group">
                <label htmlFor={bitrateId} className="field-label">
                  Bitrate (kbps, {MATCH_REC_MIN_BITRATE_KBPS}–{MATCH_REC_MAX_BITRATE_KBPS})
                </label>
                <input
                  id={bitrateId}
                  name="match_bitrate_kbps"
                  type="number"
                  min={MATCH_REC_MIN_BITRATE_KBPS}
                  max={MATCH_REC_MAX_BITRATE_KBPS}
                  step={100}
                  className="field-input field-input-mono"
                  value={configDraft.bitrate_kbps}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      bitrate_kbps: Math.round(
                        parseFiniteOr(e.target.value, prev.bitrate_kbps),
                      ),
                    }));
                  }}
                />
              </div>
            </div>

            <div className="grid-3">
              <div className="field-group">
                <label htmlFor={maxDimId} className="field-label">
                  Max Video Edge (px)
                </label>
                <input
                  id={maxDimId}
                  name="match_max_dimension_px"
                  type="number"
                  min={MATCH_REC_MIN_DIMENSION_PX}
                  max={MATCH_REC_MAX_DIMENSION_PX}
                  step={16}
                  className="field-input field-input-mono"
                  value={configDraft.max_dimension_px}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      max_dimension_px: Math.round(
                        parseFiniteOr(e.target.value, prev.max_dimension_px),
                      ),
                    }));
                  }}
                />
              </div>

              <div className="field-group">
                <label htmlFor={stopGraceId} className="field-label">
                  Stop Grace Window (s)
                </label>
                <input
                  id={stopGraceId}
                  name="match_stop_grace_s"
                  type="number"
                  min={MATCH_REC_MIN_STOP_GRACE_S}
                  max={MATCH_REC_MAX_STOP_GRACE_S}
                  step="any"
                  className="field-input field-input-mono"
                  value={configDraft.stop_grace_s}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      stop_grace_s: parseFiniteOr(e.target.value, prev.stop_grace_s),
                    }));
                  }}
                />
              </div>

              <div className="field-group">
                <label htmlFor={maxDurId} className="field-label">
                  Max Session Duration (s)
                </label>
                <input
                  id={maxDurId}
                  name="match_max_duration_s"
                  type="number"
                  min={MATCH_REC_MIN_MAX_DURATION_S}
                  max={MATCH_REC_MAX_MAX_DURATION_S}
                  step="any"
                  className="field-input field-input-mono"
                  value={configDraft.max_duration_s}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      max_duration_s: parseFiniteOr(e.target.value, prev.max_duration_s),
                    }));
                  }}
                />
              </div>
            </div>

            <div className="grid-3">
              <div className="field-group">
                <label htmlFor={fragIntervalId} className="field-label">
                  Fragment Flush Interval (s)
                </label>
                <input
                  id={fragIntervalId}
                  name="match_fragment_interval_s"
                  type="number"
                  min={MATCH_REC_MIN_FRAGMENT_INTERVAL_S}
                  max={MATCH_REC_MAX_FRAGMENT_INTERVAL_S}
                  step="any"
                  className="field-input field-input-mono"
                  value={configDraft.fragment_interval_s}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    setConfigDraft((prev) => ({
                      ...prev,
                      fragment_interval_s: parseFiniteOr(
                        e.target.value,
                        prev.fragment_interval_s,
                      ),
                    }));
                  }}
                />
              </div>

              <div className="field-group">
                <label htmlFor={maxDiskId} className="field-label">
                  Max Disk Quota (GiB)
                </label>
                <input
                  id={maxDiskId}
                  name="match_max_disk_gib"
                  type="number"
                  min={MATCH_REC_MIN_DISK_GIB}
                  max={MATCH_REC_MAX_DISK_GIB}
                  step="any"
                  className="field-input field-input-mono"
                  value={Number((configDraft.max_disk_bytes / BYTES_PER_GIB).toFixed(3))}
                  disabled={disabled || configBusy}
                  onChange={(e) => {
                    setConfigDirty(true);
                    const gib = parseFiniteOr(
                      e.target.value,
                      configDraft.max_disk_bytes / BYTES_PER_GIB,
                    );
                    setConfigDraft((prev) => ({
                      ...prev,
                      max_disk_bytes: Math.round(gib * BYTES_PER_GIB),
                    }));
                  }}
                />
              </div>

              <div className="field-group" style={{justifyContent: 'flex-end'}}>
                <label className="check-label" htmlFor={recTelemetryId}>
                  <input
                    id={recTelemetryId}
                    name="match_record_telemetry"
                    type="checkbox"
                    checked={configDraft.record_telemetry}
                    disabled={disabled || configBusy}
                    onChange={(e) => {
                      setConfigDirty(true);
                      setConfigDraft((prev) => ({
                        ...prev,
                        record_telemetry: e.target.checked,
                      }));
                    }}
                  />
                  <span>Record 10 Hz Pose &amp; FMS Telemetry</span>
                </label>
              </div>
            </div>

            <div className="match-settings-footer">
              <span
                className={`match-settings-status ${
                  !configValidation.valid || configFeedback?.tone === 'fault'
                    ? 'text-fault'
                    : configFeedback?.tone === 'ok'
                      ? 'text-ok'
                      : 'field-hint'
                }`}
              >
                {!configValidation.valid
                  ? configValidation.error
                  : configFeedback?.text ||
                    (disabled
                      ? 'Match Lock active — unlock to modify recorder settings.'
                      : 'Settings apply to the next recorded match.')}
              </span>
              <div className="row-wrap" style={{gap: '8px'}}>
                <button
                  type="button"
                  className="btn btn-compact"
                  disabled={disabled || configBusy || !configDirty}
                  onClick={() => {
                    setConfigDraft({...liveStatus.config});
                    setConfigDirty(false);
                    setConfigFeedback(null);
                  }}
                >
                  Reset
                </button>
                <button
                  type="submit"
                  className="btn btn-primary btn-compact"
                  disabled={disabled || configBusy || !configValidation.valid}
                >
                  {configBusy ? 'Applying…' : 'Apply Settings'}
                </button>
              </div>
            </div>
          </form>
        </details>
      </section>

      {listError && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <div className="alert-body">
            <span className="alert-title">Match archive error</span>
            <p className="alert-detail">{listError}</p>
          </div>
        </div>
      )}

      {/* Main Split: Match Library Sidebar + Synchronized Multi-Camera Player */}
      <div className="match-workspace-grid">
        {/* Left: Match Library Sidebar */}
        <aside className="panel panel-tight match-library-panel" aria-label="Recorded matches">
          <div className="panel-header">
            <div className="row-wrap" style={{gap: '8px'}}>
              <h3 className="panel-heading">Match Library</h3>
              <span className="badge badge-neutral mono">{matches.length}</span>
            </div>
            <button
              type="button"
              className="btn btn-compact"
              disabled={loadingList}
              onClick={() => void loadMatchList()}
            >
              <IconRefresh size={13} />
              <span>{loadingList ? 'Refreshing…' : 'Refresh'}</span>
            </button>
          </div>

          {matches.length === 0 ? (
            <div className="empty-state match-empty-sidebar">
              <IconArchive size={24} />
              <p>
                <strong>No match videos yet.</strong>
              </p>
              <p className="field-hint">
                Click <strong>Record Match</strong> above or connect to FMS to auto-record enabled matches.
              </p>
            </div>
          ) : (
            <ul className="match-card-list" aria-label="Recorded match list">
              {matches.map((m) => {
                const isSelected = selectedMatch?.match_id === m.match_id;
                const badge = formatMatchStatusBadge(m.status);
                const eventPills = MATCH_EVENT_DESCRIPTORS.filter(
                  (d) => (m.event_counts[d.kind] ?? 0) > 0,
                );
                return (
                  <li key={m.match_id}>
                    <button
                      type="button"
                      className={`match-card ${isSelected ? 'match-card-active' : ''}`}
                      aria-current={isSelected ? 'true' : undefined}
                      onClick={() => setSelectedMatchId(m.match_id)}
                    >
                      <div className="match-card-header">
                        <span className="match-card-title">{m.label}</span>
                        <StatusBadge severity={badge.severity} label={badge.label} />
                      </div>
                      <span className="match-card-sub mono">
                        {formatMatchStartedUtc(m.started_utc)}
                      </span>
                      <div className="match-card-stats mono">
                        <span>{formatMatchClock(m.duration_s)}</span>
                        <span>
                          {m.tracks.length} {m.tracks.length === 1 ? 'cam' : 'cams'}
                        </span>
                        <span>{formatMatchBytes(m.total_bytes)}</span>
                      </div>
                      {eventPills.length > 0 && (
                        <div className="match-card-events">
                          {eventPills.map((ev) => (
                            <span
                              key={ev.kind}
                              className={`match-event-count match-event-count-${ev.severity} mono`}
                            >
                              {ev.shortLabel} {m.event_counts[ev.kind] ?? 0}
                            </span>
                          ))}
                        </div>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        {/* Main: Synchronized Multi-Camera Player + Telemetry Timeline */}
        <section className="panel panel-tight match-player-panel" aria-label="Match video playback">
          {!selectedMatch ? (
            <div className="empty-state">
              <IconPlay size={28} />
              <p>
                <strong>Select a recorded match to inspect synchronized multi-camera playback.</strong>
              </p>
              <p className="field-hint">
                Every camera records its own hardware H.264 fragmented MP4 track alongside 10 Hz pose &amp; FMS telemetry.
              </p>
            </div>
          ) : (
            <div className="stack-md">
              {/* Selected Match Header */}
              <div className="match-player-header">
                <div className="stack-xs">
                  <div className="row-wrap" style={{gap: '8px'}}>
                    <h3 className="panel-heading">{selectedMatch.label}</h3>
                    <StatusBadge
                      severity={formatMatchStatusBadge(selectedMatch.status).severity}
                      label={formatMatchStatusBadge(selectedMatch.status).label}
                    />
                    {selectedMatch.trigger_reason && (
                      <span className="badge badge-neutral mono">
                        {selectedMatch.trigger_reason}
                      </span>
                    )}
                  </div>
                  <span className="field-hint mono">
                    {formatMatchStartedUtc(selectedMatch.started_utc)} ·{' '}
                    {formatMatchClock(effectiveDurationS)} ·{' '}
                    {formatMatchBytes(selectedMatch.total_bytes)}
                  </span>
                </div>

                <div className="row-wrap" style={{gap: '8px'}}>
                  {focusedCameraKey && (
                    <button
                      type="button"
                      className="btn btn-compact"
                      onClick={() => setFocusedCameraKey(null)}
                    >
                      All Cameras ({selectedMatch.tracks.length})
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-compact"
                    disabled={!selectedMatch.has_telemetry && selectedSamples.length === 0}
                    onClick={() => handleDownloadTelemetryJson(selectedMatch)}
                  >
                    <IconDownload size={14} />
                    <span>Download Telemetry JSON</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger btn-compact"
                    disabled={
                      disabled ||
                      selectedMatch.status === 'recording' ||
                      deletingMatchId === selectedMatch.match_id
                    }
                    title={
                      selectedMatch.status === 'recording'
                        ? 'Stop recording before deleting the active match.'
                        : disabled
                          ? 'Unlock Match Lock to delete match recordings.'
                          : 'Delete this match and all of its camera tracks.'
                    }
                    onClick={() => void handleDeleteSelectedMatch()}
                  >
                    <IconTrash size={14} />
                    <span>
                      {deletingMatchId === selectedMatch.match_id
                        ? 'Deleting…'
                        : 'Delete Match'}
                    </span>
                  </button>
                </div>
              </div>

              {selectedMatch.status === 'recovered' && (
                <div className="alert-banner alert-banner-warn" role="status">
                  <span className="alert-icon">
                    <IconAlertTriangle size={18} />
                  </span>
                  <div className="alert-body">
                    <span className="alert-title">
                      Power-Cut Recovered Match Recording
                    </span>
                    <p className="alert-detail">
                      Recording ended unexpectedly before clean finalization. Fragmented MP4 tracks were flushed every{' '}
                      {selectedMatch.fragment_interval_s.toFixed(1)}s and remain playable up to the final flushed fragment.
                    </p>
                  </div>
                </div>
              )}

              {/* Synchronized Multi-Camera Video Grid */}
              <div
                className={`match-video-grid ${
                  visibleTracks.length === 1 ? 'match-video-grid-solo' : ''
                }`}
              >
                {visibleTracks.map((track) => {
                  const isFocused = focusedCameraKey === track.camera_key;
                  const resolvedUrl = track.video_url
                    ? getMatchVideoUrl(track.video_url)
                    : track.filename
                      ? getMatchVideoUrl(selectedMatch.match_id, track.filename)
                      : '';
                  const isMaster =
                    playableTracks.length > 0 &&
                    playableTracks[0].camera_key === track.camera_key;

                  return (
                    <div key={track.camera_key} className="match-video-tile">
                      <div className="match-video-tile-bar">
                        <div className="match-video-tile-title">
                          <strong>{track.camera_name}</strong>
                          <span className="field-hint mono">
                            {track.width > 0 && track.height > 0
                              ? `${track.width}×${track.height}`
                              : 'Video'}{' '}
                            · {Math.round(track.fps)} fps · {formatMatchBytes(track.bytes_written)}
                          </span>
                        </div>
                        <div className="row-wrap" style={{gap: '6px'}}>
                          {selectedMatch.tracks.length > 1 && (
                            <button
                              type="button"
                              className="btn btn-compact pipe-mini-btn"
                              aria-pressed={isFocused}
                              onClick={() =>
                                setFocusedCameraKey(isFocused ? null : track.camera_key)
                              }
                            >
                              {isFocused ? 'All Cameras' : 'Focus'}
                            </button>
                          )}
                          {resolvedUrl && (
                            <a
                              className="btn btn-compact pipe-mini-btn"
                              href={resolvedUrl}
                              download={track.filename || `${track.camera_key}.mp4`}
                            >
                              <IconDownload size={12} />
                              <span>MP4</span>
                            </a>
                          )}
                        </div>
                      </div>

                      {track.playable_in_browser && resolvedUrl ? (
                        <div className="match-video-stage">
                          <video
                            key={buildMatchVideoElementKey(
                              selectedMatch.match_id,
                              selectedMatch.status,
                              track.camera_key,
                            )}
                            data-video-key={buildMatchVideoElementKey(
                              selectedMatch.match_id,
                              selectedMatch.status,
                              track.camera_key,
                            )}
                            ref={(el) => {
                              if (el) {
                                videoRefs.current.set(track.camera_key, el);
                              } else {
                                videoRefs.current.delete(track.camera_key);
                              }
                            }}
                            src={resolvedUrl}
                            className="match-video-el"
                            preload="metadata"
                            playsInline
                            muted
                            onClick={togglePlayPause}
                            onLoadedMetadata={(e) => {
                              const dur = e.currentTarget.duration;
                              if (isMaster && Number.isFinite(dur) && dur > 0) {
                                setVideoDurationS(dur);
                              }
                              e.currentTarget.playbackRate = speedRef.current;
                              drawTrackOverlay(track.camera_key, e.currentTarget.currentTime);
                            }}
                            onTimeUpdate={(e) => {
                              drawTrackOverlay(track.camera_key, e.currentTarget.currentTime);
                            }}
                            onSeeked={(e) => {
                              drawTrackOverlay(track.camera_key, e.currentTarget.currentTime);
                            }}
                            onEnded={() => {
                              if (isMaster) setPlaying(false);
                            }}
                          />
                          <canvas
                            ref={(el) => {
                              if (el) {
                                overlayCanvasRefs.current.set(track.camera_key, el);
                              } else {
                                overlayCanvasRefs.current.delete(track.camera_key);
                              }
                            }}
                            className="match-video-overlay"
                            aria-hidden="true"
                          />
                        </div>
                      ) : (
                        <div className="match-video-fallback">
                          <canvas
                            ref={(el) => {
                              if (el) {
                                overlayCanvasRefs.current.set(track.camera_key, el);
                              } else {
                                overlayCanvasRefs.current.delete(track.camera_key);
                              }
                            }}
                            className="match-video-overlay"
                            aria-hidden="true"
                          />
                          <div className="match-video-fallback-body">
                            <span className="badge badge-neutral mono">
                              {track.codec || 'non-browser track'}
                            </span>
                            <p className="field-hint">
                              Browser video preview unavailable for this track codec (
                              {track.frames_written} frames captured). Synchronized
                              detection overlays &amp; telemetry timeline remain active.
                            </p>
                            {resolvedUrl && (
                              <a
                                className="btn btn-compact"
                                href={resolvedUrl}
                                download={track.filename || `${track.camera_key}.bin`}
                              >
                                <IconDownload size={13} />
                                <span>Download Raw Track</span>
                              </a>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Unified Master Transport Bar */}
              <div className="match-transport-bar" aria-label="Synchronized video transport">
                <div className="match-transport-controls">
                  <button
                    type="button"
                    className="btn btn-primary btn-compact match-play-btn"
                    onClick={togglePlayPause}
                    aria-label={playing ? 'Pause playback' : 'Play playback'}
                  >
                    {playing ? <IconPause size={14} /> : <IconPlay size={14} />}
                    <span>{playing ? 'Pause' : 'Play'}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => seekAllVideos(playheadS - TIMELINE_SKIP_SECONDS)}
                  >
                    -{TIMELINE_SKIP_SECONDS}s
                  </button>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => seekAllVideos(playheadS - frameStepS)}
                  >
                    -1f
                  </button>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => seekAllVideos(playheadS + frameStepS)}
                  >
                    +1f
                  </button>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => seekAllVideos(playheadS + TIMELINE_SKIP_SECONDS)}
                  >
                    +{TIMELINE_SKIP_SECONDS}s
                  </button>
                </div>

                <div className="match-transport-readout">
                  <StatusBadge severity={currentPhaseSev} label={currentPhaseLabel} />
                  <span className="mono match-clock-readout">
                    {formatMatchClock(playheadS, true)} /{' '}
                    {formatMatchClock(effectiveDurationS, true)}
                  </span>
                </div>

                <div
                  className="match-speed-group"
                  role="group"
                  aria-label="Playback speed"
                >
                  {PLAYBACK_SPEEDS.map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      className={`btn btn-compact match-speed-btn ${
                        playbackSpeed === spd ? 'btn-primary' : ''
                      }`}
                      aria-pressed={playbackSpeed === spd}
                      onClick={() => applyPlaybackSpeed(spd)}
                    >
                      {spd}x
                    </button>
                  ))}
                </div>
              </div>

              {/* Zero-Shift Frame-Synced Detection Overlay Toggles */}
              <div
                className="match-overlay-bar"
                role="group"
                aria-label="Playback detection overlay toggles"
              >
                <div className="match-overlay-chips">
                  <label className="check-label overlay-toggle-chip match-overlay-chip">
                    <input
                      name="match_overlay_enabled"
                      type="checkbox"
                      checked={overlayOpts.enabled}
                      onChange={(e) =>
                        setOverlayOpts((prev) => ({
                          ...prev,
                          enabled: e.target.checked,
                        }))
                      }
                    />
                    <span>Overlays</span>
                  </label>
                  <label className="check-label overlay-toggle-chip match-overlay-chip">
                    <input
                      name="match_overlay_quads"
                      type="checkbox"
                      checked={overlayOpts.showQuads}
                      disabled={!overlayOpts.enabled}
                      onChange={(e) =>
                        setOverlayOpts((prev) => ({
                          ...prev,
                          showQuads: e.target.checked,
                        }))
                      }
                    />
                    <span>Quads</span>
                  </label>
                  <label className="check-label overlay-toggle-chip match-overlay-chip">
                    <input
                      name="match_overlay_ids"
                      type="checkbox"
                      checked={overlayOpts.showIds}
                      disabled={!overlayOpts.enabled}
                      onChange={(e) =>
                        setOverlayOpts((prev) => ({
                          ...prev,
                          showIds: e.target.checked,
                        }))
                      }
                    />
                    <span>IDs</span>
                  </label>
                  <label className="check-label overlay-toggle-chip match-overlay-chip">
                    <input
                      name="match_overlay_rejected"
                      type="checkbox"
                      checked={overlayOpts.showRejected}
                      disabled={!overlayOpts.enabled}
                      onChange={(e) =>
                        setOverlayOpts((prev) => ({
                          ...prev,
                          showRejected: e.target.checked,
                        }))
                      }
                    />
                    <span>Rejected</span>
                  </label>
                  <label className="check-label overlay-toggle-chip match-overlay-chip">
                    <input
                      name="match_overlay_corners"
                      type="checkbox"
                      checked={overlayOpts.showCorners}
                      disabled={!overlayOpts.enabled}
                      onChange={(e) =>
                        setOverlayOpts((prev) => ({
                          ...prev,
                          showCorners: e.target.checked,
                        }))
                      }
                    />
                    <span>Corners</span>
                  </label>
                  <label className="check-label overlay-toggle-chip match-overlay-chip">
                    <input
                      name="match_overlay_objects"
                      type="checkbox"
                      checked={overlayOpts.showObjects}
                      disabled={!overlayOpts.enabled}
                      onChange={(e) =>
                        setOverlayOpts((prev) => ({
                          ...prev,
                          showObjects: e.target.checked,
                        }))
                      }
                    />
                    <span>Objects</span>
                  </label>
                </div>
                <span className="field-hint mono match-overlay-status">
                  {loadingOverlays
                    ? 'Loading overlays…'
                    : hasAnyLoadedOverlays
                      ? overlayOpts.enabled
                        ? 'Overlays synced'
                        : 'Overlays hidden'
                      : 'No overlays recorded'}
                </span>
              </div>

              {/* Master Scrubber with Phase Segments & Clickable Event Markers */}
              <div className="match-timeline-box">
                <div className="match-scrubber-wrap">
                  <div className="match-phase-track" aria-hidden="true">
                    {phaseSegments.map((seg, i) => (
                      <span
                        key={`${seg.phase}-${i}`}
                        className={`match-phase-seg match-phase-seg-${seg.phase}`}
                        style={{
                          insetInlineStart: `${seg.startPct.toFixed(2)}%`,
                          inlineSize: `${seg.widthPct.toFixed(2)}%`,
                        }}
                      />
                    ))}
                  </div>

                  <div className="match-markers-layer" aria-label="Telemetry event markers">
                    {eventMarkers.map((mk, i) => (
                      <button
                        key={`${mk.event}-${mk.tS}-${i}`}
                        type="button"
                        className={`match-event-marker match-event-marker-${mk.severity}`}
                        style={{insetInlineStart: `${mk.pct.toFixed(2)}%`}}
                        title={`${mk.label} at ${formatMatchClock(mk.tS, true)}`}
                        aria-label={`Jump to ${mk.label} at ${formatMatchClock(mk.tS, true)}`}
                        onClick={() => seekAllVideos(mk.tS)}
                      />
                    ))}
                  </div>

                  <input
                    type="range"
                    className="field-range match-scrubber-input"
                    aria-label="Match timeline scrubber"
                    min={0}
                    max={Math.max(effectiveDurationS, 0.1)}
                    step="any"
                    value={Math.min(playheadS, Math.max(effectiveDurationS, 0.1))}
                    onChange={(e) => seekAllVideos(Number(e.currentTarget.value))}
                  />
                </div>

                {/* Clickable Event Jump Chips */}
                <div className="match-event-chips" role="group" aria-label="Jump to telemetry event">
                  {MATCH_EVENT_DESCRIPTORS.map((desc) => {
                    const count =
                      selectedSamples.length > 0
                        ? selectedSamples.filter((s) => s.events.includes(desc.kind)).length
                        : (selectedMatch.event_counts[desc.kind] ?? 0);
                    return (
                      <button
                        key={desc.kind}
                        type="button"
                        className={`btn btn-compact match-event-chip match-event-chip-${desc.severity}`}
                        disabled={count === 0 || selectedSamples.length === 0}
                        onClick={() => {
                          const nextT = findNextEventTime(
                            selectedSamples,
                            playheadS,
                            desc.kind,
                          );
                          if (nextT !== null) seekAllVideos(nextT);
                        }}
                      >
                        <span>{desc.label}</span>
                        <span className="mono">{count}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Telemetry Playhead HUD */}
              <div className="match-telemetry-hud" aria-label="Playhead telemetry">
                {loadingTelemetry && selectedSamples.length === 0 ? (
                  <p className="field-hint">Loading match telemetry…</p>
                ) : !currentSample ? (
                  <p className="field-hint">
                    No telemetry samples recorded for this match.
                  </p>
                ) : (
                  <div className="stack-sm">
                    <div className="match-hud-kpis">
                      <div className="match-hud-kpi">
                        <span className="kpi-focal-label">Fused Pose</span>
                        <span className="mono match-hud-val">
                          {currentSample.fusion.valid
                            ? `(${currentSample.fusion.x_m.toFixed(2)}, ${currentSample.fusion.y_m.toFixed(2)}) m`
                            : 'NO POSE'}
                        </span>
                      </div>
                      <div className="match-hud-kpi">
                        <span className="kpi-focal-label">Heading</span>
                        <span className="mono match-hud-val">
                          {currentSample.fusion.valid
                            ? `${currentSample.fusion.yaw_deg.toFixed(1)}°`
                            : '—'}
                        </span>
                      </div>
                      <div className="match-hud-kpi">
                        <span className="kpi-focal-label">Tags</span>
                        <span className="mono match-hud-val">
                          {currentSample.fusion.tag_count}
                        </span>
                      </div>
                      <div className="match-hud-kpi">
                        <span className="kpi-focal-label">Disagreement</span>
                        <span
                          className={`mono match-hud-val ${
                            currentSample.fusion.disagreement_alert ? 'text-fault' : ''
                          }`}
                        >
                          {currentSample.fusion.max_disagreement_m.toFixed(2)} m
                        </span>
                      </div>
                      <div className="match-hud-kpi">
                        <span className="kpi-focal-label">Cameras</span>
                        <span className="mono match-hud-val">
                          {currentSample.fusion.contributing_cameras.length > 0
                            ? currentSample.fusion.contributing_cameras.join(', ')
                            : 'None'}
                        </span>
                      </div>
                    </div>

                    {currentSample.cameras.length > 0 && (
                      <div className="table-wrapper">
                        <table className="data-table match-hud-table">
                          <caption className="visually-hidden">
                            Per-camera telemetry at playhead
                          </caption>
                          <thead>
                            <tr>
                              <th scope="col">Camera</th>
                              <th scope="col">Pose Trust</th>
                              <th scope="col">Tags</th>
                              <th scope="col">Ambiguity</th>
                              <th scope="col">Reproj</th>
                              <th scope="col">FPS</th>
                            </tr>
                          </thead>
                          <tbody>
                            {currentSample.cameras.map((cam) => {
                              const trust = getPoseTrustDisplay(cam.pose_trust);
                              return (
                                <tr key={cam.key}>
                                  <td className="mono">{cam.name}</td>
                                  <td>
                                    <StatusBadge
                                      severity={trust.severity}
                                      label={trust.label}
                                    />
                                  </td>
                                  <td className="mono">
                                    {cam.tag_count > 0
                                      ? `${cam.tag_count} (${cam.tag_ids.map((id) => `#${id}`).join(', ')})`
                                      : '0'}
                                  </td>
                                  <td
                                    className={`mono ${
                                      cam.high_ambiguity_warning ? 'text-warn' : ''
                                    }`}
                                  >
                                    {cam.ambiguity.toFixed(2)}
                                  </td>
                                  <td className="mono">
                                    {cam.reproj_error_px.toFixed(2)} px
                                  </td>
                                  <td className="mono">{cam.fps.toFixed(1)}</td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
});
