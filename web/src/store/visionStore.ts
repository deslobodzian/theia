import {useSyncExternalStore} from 'react';
import {
  classifyCalibrationCaptureError,
  type CalibrationRejectionKind,
} from '../components/calibrationGuidance';
import {
  LiveVisionTransport,
  TransportError,
  type LiveTransportOptions,
  type VisionTransport,
} from '../protocol/visionClient';
import {
  DEFAULT_FMS_STREAM_POLICY,
  DEFAULT_THUMB_HEIGHT_PX,
  DEFAULT_THUMB_WIDTH_PX,
  MS_PER_S,
  normalizeAssetCatalog,
  normalizeCameraState,
  normalizeCameraStatus,
  normalizeField3dState,
  normalizeFmsState,
  normalizeFmsStreamPolicy,
  normalizeMatchRecordingStatus,
  normalizeMlCapabilities,
  normalizeSlamSummary,
  resolveFmsStreamActiveMode,
  resolveRadioBandwidthLimitKbps,
  STALE_FRAME_THRESHOLD_MS,
  THUMB_STALE_THRESHOLD_MS,
  type AppSnapshot,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationStartRequest,
  type CameraConfigPatch,
  type CameraOsFault,
  type CameraRebindResponse,
  type CameraState,
  type CameraStatus,
  type CatalogAssetStatus,
  type CatalogDownloadResponse,
  type ConnectionState,
  type CopyFromCameraRequest,
  type DeleteCalibrationSampleResponse,
  type FaultScenarioId,
  type Field3dState,
  type FieldLayoutRequest,
  type FieldMeshUploadResponse,
  type FmsStreamPolicy,
  type FmsStreamPolicyResponse,
  type FrameResult,
  type FusionConfigPatch,
  type FusionState,
  type ImportCalibrationResponse,
  type LatencyCalibrationCancelResponse,
  type LatencyCalibrationFinishResponse,
  type LatencyCalibrationStartResponse,
  type MatchListResponse,
  type MatchOverlaysResponse,
  type MatchRecordingConfigPatch,
  type MatchStartStopResponse,
  type MatchTelemetryResponse,
  type MlCapabilities,
  type MlModelUploadResponse,
  type Nt4ConfigPatch,
  type OverlayOptions,
  type Pose2d,
  type QuarantineClearResponse,
  type RecordedEntry,
  type SlamCloudData,
  type SlamGridData,
  type SlamMapConfigPatch,
  type SlamSummary,
  type SnapshotCaptureResponse,
  type StreamViewMode,
  type TalosConfigPatch,
  type TransportMode,
  type Vis2Packet,
} from '../types';

/** Default detail-view overlay toggles (depth heatmap enabled by default when a depth stage is active). */
export const DEFAULT_OVERLAY_OPTIONS: OverlayOptions = {
  showQuads: true,
  showCornerIndices: false,
  showTagIds: true,
  showRejected: true,
  showObjects: true,
  showDepth: true,
  showCrosshair: true,
};

/**
 * Mutable, pre-allocated per-camera frame buffer stored strictly OUTSIDE React state.
 * Buffers are reused across frames so browser heap stays flat over a multi-hour match day.
 */
export interface CameraFrameBuffer {
  stableKey: string;
  cameraName: string;
  /** Transmitted pixel dimensions */
  width: number;
  height: number;
  /** Original full-resolution detector coordinate dimensions */
  sourceWidth: number;
  sourceHeight: number;
  isThumb: boolean;
  /** Reusable grayscale pixel storage (subarray 0..width*height is active when !isJpegFrame) */
  pixels: Uint8Array;
  pixelCapacity: number;
  pixelLength: number;
  /** Decoded JPEG ImageBitmap (drawn directly on canvas; always closed before replacing/clearing) */
  bitmap: ImageBitmap | null;
  bitmapWidth: number;
  bitmapHeight: number;
  /** True when the active frame image is JPEG ImageBitmap; false for raw Gray8 pixels */
  isJpegFrame: boolean;
  /** Single-in-flight JPEG decode coalescing state (prevents unbounded decode queues) */
  decodeInFlight: boolean;
  pendingJpeg: Uint8Array;
  pendingJpegCapacity: number;
  pendingJpegLength: number;
  pendingJpegWidth: number;
  pendingJpegHeight: number;
  /** Generation counter incremented on dispose so stale async bitmaps are closed immediately */
  generation: number;
  /** Reusable RGBA scratch for ImageData (allocated only when width*height changes) */
  rgba: Uint8ClampedArray;
  rgbaWidth: number;
  rgbaHeight: number;
  imageData: ImageData | null;
  /** Reusable offscreen scratch canvas so DPR-scaled overlays never re-allocate */
  scratchCanvas: HTMLCanvasElement | null;
  scratchCtx: CanvasRenderingContext2D | null;
  /** Incremented whenever fresh pixels are written */
  pixelVersion: number;
  /** Last pixelVersion uploaded to scratchCanvas */
  lastUploadedPixelVersion: number;
  /** Monotonic performance.now() timestamp when the last NEW frame sequence arrived */
  lastPacketLocalMs: number;
  /** Server-reported frame age at packet arrival */
  serverFrameAgeMs: number;
  sequence: number;
  result: FrameResult | null;
  estimatedBitrateKbps: number;
  actualFps: number;
  latencyMs: number;
  status: CameraStatus;
  osFault: CameraOsFault;
  identifyActive: boolean;
  calibratedForResolution: boolean;
}

export interface VisionUiState {
  snapshot: AppSnapshot | null;
  connectionState: ConnectionState;
  transportMode: TransportMode;
  lastError: string | null;
  lastErrorLocked: boolean;
  lastErrorStatus: number | null;
  lastErrorCode: string | null;
  lastUpdateLocalMs: number | null;
  selectedCameraKey: string | null;
  activeView: StreamViewMode;
  isMatchLocked: boolean;
  /** Monotonic counter bumped on throttled telemetry refresh or immediate state change */
  revision: number;
}

export interface CalibrationCaptureOutcome {
  accepted: boolean;
  snapshot: AppSnapshot | null;
  /** Concise local feedback for routine rejections (never pushed to global header). */
  rejectionMessage: string | null;
  /** Stable rejection kind so identical retries keep one calm local notice without re-announcing. */
  rejectionKind: CalibrationRejectionKind | null;
  /** True when the failure is a blocking fault (Match Lock, disconnect, resolution mismatch). */
  blocking: boolean;
}

export interface VisionStoreOptions {
  initialMode?: TransportMode;
  liveOptions?: LiveTransportOptions;
  /** Throttle interval in ms for low-rate React telemetry updates (overrides per-view defaults). */
  uiThrottleMs?: number;
  createLiveTransport?: () => VisionTransport;
  createReplayTransport?: () => VisionTransport | Promise<VisionTransport>;
}

// UI telemetry throttle, staleness watchdogs, and reusable buffer sizing.
const MAP_UI_THROTTLE_MS = 66; // ~15 Hz for readouts. Canvas consumes each solve directly.
const DEFAULT_UI_THROTTLE_MS = 165; // ~6 Hz cap on React telemetry re-renders
const STALE_WATCHDOG_INTERVAL_MS = 500; // Watchdog cadence to tick HUD ages if all packets halt
const LINK_SILENCE_TICK_MS = 1000; // Live link silence before watchdog forces a UI age tick
// Exceeds background state poll interval (2500 ms) so paused streams trust server age until snapshots stall.
const PAUSED_STREAM_SNAPSHOT_STALE_MS = 3500;
const SERVER_STATE_PUSH_INTERVAL_MS = 2000; // Matches kWsStatePushIntervalNs in server/vision_server.cc
const INITIAL_JPEG_BUFFER_BYTES = 32 * 1024; // 32 KiB reusable JPEG scratch allocation
const INITIAL_GRAY8_BUFFER_BYTES = DEFAULT_THUMB_WIDTH_PX * DEFAULT_THUMB_HEIGHT_PX;

function detectInitialModeFromUrl(): TransportMode {
  if (typeof window === 'undefined') return 'live';
  try {
    const params = new URLSearchParams(window.location.search);
    if (params.get('mode') === 'replay') return 'replay';
  } catch {
    // Ignore invalid search params
  }
  return 'live';
}

export class VisionStore {
  private readonly uiThrottleMs?: number;
  private readonly createLive: () => VisionTransport;
  private readonly createReplay: () => VisionTransport | Promise<VisionTransport>;

  private transport: VisionTransport | null = null;
  private transportAttachSeq = 0;
  private started = false;
  private transportMode: TransportMode;
  private connectionState: ConnectionState = 'disconnected';
  private snapshot: AppSnapshot | null = null;
  private lastSnapshotLocalMs = 0;
  private lastUpdateLocalMs: number | null = null;
  private lastError: string | null = null;
  private lastErrorLocked = false;
  private lastErrorStatus: number | null = null;
  private lastErrorCode: string | null = null;
  private selectedCameraKey: string | null = null;
  private activeView: StreamViewMode = 'overview';
  private revision = 0;

  /** High-rate frame buffers — strictly outside React state! */
  private readonly buffers = new Map<string, CameraFrameBuffer>();
  /** High-rate latest fusion & truth — read directly by fieldCanvas in rAF! */
  private latestFusion: FusionState | null = null;
  private lastFusionLocalMs = 0;
  // Null until a dedicated map update arrives (older servers only send VIS2).
  private fusionAgeAtReceiptMs: number | null = null;
  private latestTruth: Pose2d | undefined = undefined;
  private latestTotalBandwidthKbps: number | null = null;
  /** High-rate binary SLAM grid & SLM1 point cloud buffers — strictly outside React state! */
  private latestSlamGrid: SlamGridData | null = null;
  private latestSlamCloud: SlamCloudData | null = null;
  private slamBufferSeq = 0;
  private slamGridInFlight = false;
  private slamCloudInFlight = false;
  private readonly slamListeners = new Set<() => void>();
  /** Binary glTF 2.0 (.glb) 3D field mesh cache — strictly outside React state! */
  private cachedFieldGlbName: string | null = null;
  private cachedFieldGlbBuffer: ArrayBuffer | null = null;
  private fieldGlbInFlightName: string | null = null;
  private fieldMeshSeq = 0;
  private readonly fieldMeshListeners = new Set<() => void>();

  private readonly listeners = new Set<() => void>();
  private throttleTimer: number | null = null;
  private staleWatchTimer: number | null = null;
  private lastUiNotifyMs = 0;
  private pendingPacketUiSync = false;

  private cachedUiState: VisionUiState;

  constructor(options: VisionStoreOptions = {}) {
    this.uiThrottleMs = options.uiThrottleMs;
    this.transportMode = options.initialMode ?? detectInitialModeFromUrl();
    this.createLive =
      options.createLiveTransport ??
      (() => new LiveVisionTransport(options.liveOptions));
    this.createReplay =
      options.createReplayTransport ??
      (() =>
        import('../mock/replayTransport').then(
          (m) => new m.ReplayVisionTransport(),
        ));

    this.cachedUiState = this.buildUiState();
  }

  private buildUiState(): VisionUiState {
    return {
      snapshot: this.snapshot,
      connectionState: this.connectionState,
      transportMode: this.transportMode,
      lastError: this.lastError,
      lastErrorLocked: this.lastErrorLocked,
      lastErrorStatus: this.lastErrorStatus,
      lastErrorCode: this.lastErrorCode,
      lastUpdateLocalMs: this.lastUpdateLocalMs,
      selectedCameraKey: this.selectedCameraKey,
      activeView: this.activeView,
      isMatchLocked: Boolean(this.snapshot?.match_lock),
      revision: this.revision,
    };
  }

  private notifyListenersImmediate(): void {
    if (this.throttleTimer !== null) {
      globalThis.clearTimeout(this.throttleTimer);
      this.throttleTimer = null;
    }
    this.pendingPacketUiSync = false;
    this.lastUiNotifyMs = performance.now();
    this.revision += 1;
    this.cachedUiState = this.buildUiState();
    for (const listener of this.listeners) {
      listener();
    }
  }

  private scheduleThrottledUiNotify(): void {
    this.pendingPacketUiSync = true;
    if (this.throttleTimer !== null) return;
    const now = performance.now();
    const elapsed = now - this.lastUiNotifyMs;
    const mapView = this.activeView === 'field' || this.activeView === 'match';
    const throttleMs = this.uiThrottleMs ?? (mapView ? MAP_UI_THROTTLE_MS : DEFAULT_UI_THROTTLE_MS);
    const delay = Math.max(0, throttleMs - elapsed);

    const flush = () => {
      this.throttleTimer = null;
      if (!this.pendingPacketUiSync) return;
      this.pendingPacketUiSync = false;
      this.mergeHighRateTelemetryIntoSnapshot();
      this.notifyListenersImmediate();
    };

    if (delay === 0) {
      flush();
    } else {
      this.throttleTimer = globalThis.setTimeout(flush, delay);
    }
  }

  /**
   * Projects lightweight telemetry (FPS, latency, detections, fusion) from mutable buffers
   * into the throttled UI snapshot. Pixel arrays are NEVER placed in React state,
   * and server-reported frame_age_ms / status are NEVER mutated or ratcheted upward.
   */
  private mergeHighRateTelemetryIntoSnapshot(nowMs = performance.now()): void {
    if (!this.snapshot) return;
    let changed = false;
    const updatedCameras: CameraState[] = this.snapshot.cameras.map((cam) => {
      const buf = this.buffers.get(cam.stable_key);
      if (!buf || !buf.result) {
        return cam;
      }
      changed = true;
      const liveAge = this.computedFrameAgeMs(cam.stable_key, nowMs);
      const staleThresholdMs = this.staleThresholdMsForCamera(cam.stable_key);
      return {
        ...cam,
        actual_fps: buf.actualFps > 0 ? buf.actualFps : cam.actual_fps,
        latency_ms: buf.latencyMs > 0 ? buf.latencyMs : cam.latency_ms,
        estimated_bitrate_kbps:
          liveAge > staleThresholdMs ? 0 : buf.estimatedBitrateKbps,
        visible_tag_count: buf.result.tags.filter((t) => t.valid).length,
        calibrated_for_resolution: buf.calibratedForResolution,
        latest_result: buf.result,
      };
    });

    if (changed || this.latestFusion) {
      this.snapshot = {
        ...this.snapshot,
        cameras: updatedCameras,
        fusion: this.latestFusion ?? this.snapshot.fusion,
        bandwidth_kbps:
          this.latestTotalBandwidthKbps ?? this.snapshot.bandwidth_kbps,
      };
    }
  }

  /** Subscribe for React useSyncExternalStore (throttled for frames, immediate for config/state). */
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getUiState = (): VisionUiState => {
    return this.cachedUiState;
  };

  start(): void {
    if (this.started) return;
    this.started = true;
    this.attachTransport(this.transportMode);
    if (this.staleWatchTimer === null) {
      // Lightweight watchdog ensures HUD ages & STALE badges tick up if ALL packets halt.
      this.staleWatchTimer = globalThis.setInterval(() => {
        const now = performance.now();
        const needsCameraTick =
          this.snapshot?.cameras.some((cam) => {
            if (!cam.enabled) return false;
            return (
              this.computedFrameAgeMs(cam.stable_key, now) >
              this.staleThresholdMsForCamera(cam.stable_key)
            );
          }) ?? false;
        const needsLinkTick =
          this.transportMode === 'live' &&
          this.lastUpdateLocalMs !== null &&
          now - this.lastUpdateLocalMs >= LINK_SILENCE_TICK_MS;
        if (needsCameraTick || needsLinkTick) {
          this.mergeHighRateTelemetryIntoSnapshot(now);
          this.notifyListenersImmediate();
        }
      }, STALE_WATCHDOG_INTERVAL_MS);
    }
  }

  private disposeCameraBuffer(buf: CameraFrameBuffer): void {
    buf.generation += 1;
    buf.decodeInFlight = false;
    buf.pendingJpegLength = 0;
    if (buf.bitmap) {
      try {
        buf.bitmap.close();
      } catch {
        // Ignore already-closed bitmap
      }
      buf.bitmap = null;
    }
    buf.bitmapWidth = 0;
    buf.bitmapHeight = 0;
    if (buf.scratchCanvas) {
      buf.scratchCanvas.width = 0;
      buf.scratchCanvas.height = 0;
      buf.scratchCanvas = null;
      buf.scratchCtx = null;
    }
    buf.imageData = null;
    buf.rgbaWidth = 0;
    buf.rgbaHeight = 0;
    buf.lastUploadedPixelVersion = -1;
  }

  private disposeAllBuffers(): void {
    for (const buf of this.buffers.values()) {
      this.disposeCameraBuffer(buf);
    }
    this.buffers.clear();
  }

  private kickJpegDecode(buf: CameraFrameBuffer, bytes: Uint8Array, length: number, w: number, h: number): void {
    if (typeof createImageBitmap !== 'function' || typeof Blob === 'undefined') {
      return;
    }
    buf.decodeInFlight = true;
    const gen = buf.generation;
    const stableKey = buf.stableKey;
    const view = new Uint8Array(bytes.buffer as ArrayBuffer, bytes.byteOffset, length);
    const blob = new Blob([view], {type: 'image/jpeg'});

    void createImageBitmap(blob).then(
      (bmp) => {
        const current = this.buffers.get(stableKey);
        if (!current || current !== buf || buf.generation !== gen) {
          try {
            bmp.close();
          } catch {
            // Ignore close errors
          }
          return;
        }
        const prev = buf.bitmap;
        buf.bitmap = bmp;
        buf.bitmapWidth = bmp.width || w;
        buf.bitmapHeight = bmp.height || h;
        buf.width = buf.bitmapWidth;
        buf.height = buf.bitmapHeight;
        buf.isJpegFrame = true;
        buf.pixelVersion += 1;
        if (prev && prev !== bmp) {
          try {
            prev.close();
          } catch {
            // Ignore close errors
          }
        }
        buf.decodeInFlight = false;

        // If a newer JPEG arrived while decoding, decode ONLY that latest coalesced frame.
        if (buf.pendingJpegLength > 0) {
          const nextLen = buf.pendingJpegLength;
          const nextW = buf.pendingJpegWidth;
          const nextH = buf.pendingJpegHeight;
          buf.pendingJpegLength = 0;
          this.kickJpegDecode(buf, buf.pendingJpeg, nextLen, nextW, nextH);
        }
      },
      () => {
        if (buf.generation !== gen) return;
        buf.decodeInFlight = false;
        if (buf.pendingJpegLength > 0) {
          const nextLen = buf.pendingJpegLength;
          const nextW = buf.pendingJpegWidth;
          const nextH = buf.pendingJpegHeight;
          buf.pendingJpegLength = 0;
          this.kickJpegDecode(buf, buf.pendingJpeg, nextLen, nextW, nextH);
        }
      },
    );
  }

  stop(): void {
    this.started = false;
    if (this.throttleTimer !== null) {
      globalThis.clearTimeout(this.throttleTimer);
      this.throttleTimer = null;
    }
    if (this.staleWatchTimer !== null) {
      globalThis.clearInterval(this.staleWatchTimer);
      this.staleWatchTimer = null;
    }
    this.transport?.stop();
    this.transport = null;
    this.disposeAllBuffers();
    this.clearSlamBuffers();
    this.clearFieldMeshCache();
  }

  private clearFieldMeshCache(): void {
    this.cachedFieldGlbName = null;
    this.cachedFieldGlbBuffer = null;
    this.fieldGlbInFlightName = null;
    this.fieldMeshSeq += 1;
    for (const listener of this.fieldMeshListeners) {
      listener();
    }
  }

  private notifyFieldMeshListeners(): void {
    this.fieldMeshSeq += 1;
    for (const listener of this.fieldMeshListeners) {
      listener();
    }
  }

  private clearSlamBuffers(): void {
    this.latestSlamGrid = null;
    this.latestSlamCloud = null;
    this.slamGridInFlight = false;
    this.slamCloudInFlight = false;
    this.slamBufferSeq += 1;
    for (const listener of this.slamListeners) {
      listener();
    }
  }

  private notifySlamListeners(): void {
    this.slamBufferSeq += 1;
    for (const listener of this.slamListeners) {
      listener();
    }
  }

  setTransportMode(mode: TransportMode): void {
    if (this.transportMode === mode && this.transport) return;
    this.transportMode = mode;
    this.lastError = null;
    this.lastErrorLocked = false;
    this.lastErrorStatus = null;
    this.lastErrorCode = null;
    this.lastUpdateLocalMs = null;
    this.lastSnapshotLocalMs = 0;
    this.lastFusionLocalMs = 0;
    this.fusionAgeAtReceiptMs = null;
    this.disposeAllBuffers();
    this.clearSlamBuffers();
    this.clearFieldMeshCache();
    this.latestFusion = null;
    this.latestTruth = undefined;
    this.latestTotalBandwidthKbps = null;
    this.snapshot = null;
    if (this.started) {
      this.attachTransport(mode);
    } else {
      this.notifyListenersImmediate();
    }
  }

  private startTransport(t: VisionTransport): void {
    this.transport = t;
    t.setStreamSelection(this.selectedCameraKey, this.activeView);
    t.start({
      onSnapshot: (snap) => this.applySnapshot(snap),
      onPacket: (pkt) => this.ingestPacket(pkt),
      onFusion: (fusion, ageMs, localMs) => {
        if (this.activeView !== 'field' && this.activeView !== 'match') return;
        this.latestFusion = fusion;
        this.latestTruth = fusion.truth;
        this.lastUpdateLocalMs = localMs;
        this.lastFusionLocalMs = localMs;
        this.fusionAgeAtReceiptMs = ageMs;
        this.scheduleThrottledUiNotify();
      },
      onLinkActivity: (localMs) => {
        this.lastUpdateLocalMs = localMs;
      },
      onConnectionChange: (state) => {
        if (this.connectionState !== state) {
          if (state === 'connected') this.fusionAgeAtReceiptMs = null;
          this.connectionState = state;
          this.notifyListenersImmediate();
        }
      },
      onError: (err) => this.recordError(err),
    });
    this.notifyListenersImmediate();
  }

  private attachTransport(mode: TransportMode): void {
    this.transport?.stop();
    this.transport = null;
    const seq = ++this.transportAttachSeq;

    if (mode === 'live') {
      this.startTransport(this.createLive());
      return;
    }

    const res = this.createReplay();
    if (res instanceof Promise) {
      this.connectionState = 'connecting';
      this.notifyListenersImmediate();
      void res.then(
        (t) => {
          if (
            !this.started ||
            this.transportMode !== 'replay' ||
            this.transportAttachSeq !== seq
          ) {
            return;
          }
          this.startTransport(t);
        },
        (err) => {
          if (!this.started || this.transportAttachSeq !== seq) return;
          this.connectionState = 'disconnected';
          this.recordError(err);
        },
      );
    } else {
      this.startTransport(res);
    }
  }

  setStreamSelection(stableKey: string | null, view: StreamViewMode): void {
    const changed =
      this.selectedCameraKey !== stableKey || this.activeView !== view;
    this.selectedCameraKey = stableKey;
    this.activeView = view;
    if (view !== 'field' && view !== 'match') this.fusionAgeAtReceiptMs = null;
    this.transport?.setStreamSelection(stableKey, view);
    if (changed) {
      this.notifyListenersImmediate();
    }
  }

  clearError(): void {
    if (
      this.lastError !== null ||
      this.lastErrorLocked ||
      this.lastErrorStatus !== null ||
      this.lastErrorCode !== null
    ) {
      this.lastError = null;
      this.lastErrorLocked = false;
      this.lastErrorStatus = null;
      this.lastErrorCode = null;
      this.notifyListenersImmediate();
    }
  }

  private recordError(err: unknown): void {
    let nextError: string;
    let nextLocked = false;
    let nextStatus: number | null = null;
    let nextCode: string | null = null;
    if (err instanceof TransportError) {
      nextError = err.message;
      nextLocked = err.locked;
      nextStatus = err.status;
      nextCode = err.code ?? null;
    } else if (err instanceof Error) {
      nextError = err.message;
    } else {
      nextError = String(err);
    }
    if (
      this.lastError === nextError &&
      this.lastErrorLocked === nextLocked &&
      this.lastErrorStatus === nextStatus &&
      this.lastErrorCode === nextCode
    ) {
      return;
    }
    this.lastError = nextError;
    this.lastErrorLocked = nextLocked;
    this.lastErrorStatus = nextStatus;
    this.lastErrorCode = nextCode;
    this.notifyListenersImmediate();
  }

  /** Applies an authoritative AppSnapshot immediately (config, match lock, faults, health). */
  applySnapshot(snap: AppSnapshot, nowMs = performance.now()): void {
    const hadNoSnapshot = this.snapshot === null;
    const normalizedCameras = Array.isArray(snap.cameras)
      ? snap.cameras.map(normalizeCameraState)
      : [];
    const mlCapabilities =
      snap.ml_capabilities !== undefined
        ? normalizeMlCapabilities(snap.ml_capabilities)
        : this.snapshot?.ml_capabilities;
    const field3d =
      snap.field_3d !== undefined
        ? normalizeField3dState(snap.field_3d)
        : this.snapshot?.field_3d;
    const prevCatalog = this.snapshot?.asset_catalog;
    const assetCatalog =
      snap.asset_catalog !== undefined
        ? normalizeAssetCatalog(snap.asset_catalog)
        : prevCatalog;
    const slam =
      snap.slam !== undefined
        ? normalizeSlamSummary(snap.slam)
        : this.snapshot?.slam;
    const fms =
      snap.fms !== undefined
        ? normalizeFmsState(snap.fms)
        : this.snapshot?.fms;
    const matchRecording =
      snap.match_recording !== undefined
        ? normalizeMatchRecordingStatus(snap.match_recording)
        : this.snapshot?.match_recording;
    const fmsStreamPolicy =
      snap.fms_stream_policy !== undefined
        ? normalizeFmsStreamPolicy(snap.fms_stream_policy)
        : (this.snapshot?.fms_stream_policy ?? DEFAULT_FMS_STREAM_POLICY);
    const fmsStreamModeActive = resolveFmsStreamActiveMode(snap);
    const radioLimitKbps = resolveRadioBandwidthLimitKbps(snap);
    const normalizedSnap: AppSnapshot = {
      ...snap,
      radio_bandwidth_limit_kbps: radioLimitKbps,
      fms_stream_policy: fmsStreamPolicy,
      fms_stream_mode_active: fmsStreamModeActive,
      stream_shed_for_fms: fmsStreamModeActive === 'shed',
      ...(mlCapabilities !== undefined ? {ml_capabilities: mlCapabilities} : {}),
      ...(field3d !== undefined ? {field_3d: field3d} : {}),
      ...(assetCatalog !== undefined ? {asset_catalog: assetCatalog} : {}),
      ...(slam !== undefined ? {slam} : {}),
      ...(fms !== undefined ? {fms} : {}),
      ...(matchRecording !== undefined ? {match_recording: matchRecording} : {}),
      cameras: normalizedCameras,
    };
    this.snapshot = normalizedSnap;
    // Clear initial startup connection errors once the first live snapshot arrives (while
    // preserving Match Lock or post-connect action errors until dismissed or resolved).
    if (hadNoSnapshot && this.lastError !== null && !this.lastErrorLocked) {
      this.lastError = null;
      this.lastErrorStatus = null;
      this.lastErrorCode = null;
    }
    // When a catalog download transitions from downloading -> installed, refresh discovered
    // models/fields if the snapshot hasn't already updated them.
    if (prevCatalog && assetCatalog) {
      let modelCompleted = false;
      let fieldCompleted = false;
      for (const nextAsset of assetCatalog) {
        if (!nextAsset.installed || nextAsset.state !== 'installed') continue;
        const prevAsset = prevCatalog.find((a) => a.id === nextAsset.id);
        if (prevAsset && (!prevAsset.installed || prevAsset.state === 'downloading')) {
          if (nextAsset.target_dir === 'fields') {
            fieldCompleted = true;
          } else {
            modelCompleted = true;
          }
        }
      }
      if (modelCompleted && this.transport) {
        void this.refreshModels();
      }
      if (fieldCompleted && this.transport) {
        this.clearFieldMeshCache();
        void this.refreshFieldMeshes();
      }
    }
    this.lastSnapshotLocalMs = nowMs;
    this.lastUpdateLocalMs = nowMs;
    // HTTP state and thumbnail responses can lag behind the live pose.
    if (this.fusionAgeAtReceiptMs !== null && this.latestFusion) {
      normalizedSnap.fusion = this.latestFusion;
    } else if (normalizedSnap.fusion) {
      this.latestFusion = normalizedSnap.fusion;
      this.lastFusionLocalMs = nowMs;
      if (normalizedSnap.fusion.truth) {
        this.latestTruth = normalizedSnap.fusion.truth;
      }
    }
    this.latestTotalBandwidthKbps = normalizedSnap.bandwidth_kbps;

    // Ensure selectedCameraKey always points to a valid stable_key when cameras exist.
    if (normalizedCameras.length > 0) {
      const stillExists =
        this.selectedCameraKey !== null &&
        normalizedCameras.some((c) => c.stable_key === this.selectedCameraKey);
      if (!stillExists) {
        this.selectedCameraKey = normalizedCameras[0].stable_key;
        this.transport?.setStreamSelection(this.selectedCameraKey, this.activeView);
      }
    }

    // Dispose buffers for any cameras removed from the snapshot (e.g. deleted offline camera).
    const activeKeys = new Set(normalizedCameras.map((c) => c.stable_key));
    for (const [key, buf] of this.buffers.entries()) {
      if (!activeKeys.has(key)) {
        this.disposeCameraBuffer(buf);
        this.buffers.delete(key);
      }
    }

    // Sync server-known fault/status metadata into existing buffers so frozen cameras show immediately.
    for (const cam of normalizedCameras) {
      const buf = this.buffers.get(cam.stable_key);
      if (buf) {
        buf.cameraName = cam.name;
        buf.status = cam.status;
        buf.osFault = cam.os_fault;
        buf.identifyActive = cam.identify_active;
        buf.calibratedForResolution = cam.calibrated_for_resolution;
        if (
          cam.os_fault === 'none' &&
          cam.status !== 'disconnected' &&
          cam.status !== 'stale' &&
          cam.frame_age_ms < STALE_FRAME_THRESHOLD_MS
        ) {
          buf.serverFrameAgeMs = cam.frame_age_ms;
        } else {
          buf.serverFrameAgeMs = Math.max(buf.serverFrameAgeMs, cam.frame_age_ms);
        }
        if (cam.latest_result && !buf.result) {
          buf.result = cam.latest_result;
        }
      }
    }

    this.notifyListenersImmediate();
  }

  /**
   * Ingests a high-rate VIS2 binary packet directly into pre-allocated mutable memory.
   * Zero React allocations on the hot path; throttles UI metadata updates per view.
   */
  ingestPacket(pkt: Vis2Packet, nowMs = performance.now()): void {
    const key = pkt.meta.stable_key;
    let buf = this.buffers.get(key);
    const reqLen = pkt.pixels.byteLength;

    if (!buf) {
      const initialCap = pkt.isJpeg
        ? Math.max(reqLen, INITIAL_JPEG_BUFFER_BYTES)
        : Math.max(reqLen, INITIAL_GRAY8_BUFFER_BYTES);
      buf = {
        stableKey: key,
        cameraName: pkt.meta.camera_name,
        width: pkt.isJpeg ? 0 : pkt.width,
        height: pkt.isJpeg ? 0 : pkt.height,
        sourceWidth: pkt.sourceWidth,
        sourceHeight: pkt.sourceHeight,
        isThumb: pkt.isThumb,
        pixels: new Uint8Array(initialCap),
        pixelCapacity: initialCap,
        pixelLength: 0,
        bitmap: null,
        bitmapWidth: 0,
        bitmapHeight: 0,
        isJpegFrame: pkt.isJpeg,
        decodeInFlight: false,
        pendingJpeg: new Uint8Array(0),
        pendingJpegCapacity: 0,
        pendingJpegLength: 0,
        pendingJpegWidth: 0,
        pendingJpegHeight: 0,
        generation: 0,
        rgba: new Uint8ClampedArray(0),
        rgbaWidth: 0,
        rgbaHeight: 0,
        imageData: null,
        scratchCanvas: null,
        scratchCtx: null,
        pixelVersion: 0,
        lastUploadedPixelVersion: -1,
        lastPacketLocalMs: 0,
        serverFrameAgeMs: pkt.meta.frame_age_ms,
        sequence: -1,
        result: null,
        estimatedBitrateKbps: 0,
        actualFps: 0,
        latencyMs: 0,
        status: pkt.meta.status,
        osFault: pkt.meta.os_fault,
        identifyActive: pkt.meta.identify_active,
        calibratedForResolution: pkt.meta.calibrated_for_resolution,
      };
      this.buffers.set(key, buf);
    }

    // Grow reusable buffer ONLY if capacity is insufficient (flat steady-state memory).
    if (reqLen > 0) {
      if (pkt.isJpeg) {
        if (buf.decodeInFlight) {
          // Single-in-flight coalescing: overwrite pending slot, dropping stale frame bytes.
          if (reqLen > buf.pendingJpegCapacity) {
            buf.pendingJpeg = new Uint8Array(reqLen);
            buf.pendingJpegCapacity = reqLen;
          }
          buf.pendingJpeg.set(pkt.pixels, 0);
          buf.pendingJpegLength = reqLen;
          buf.pendingJpegWidth = pkt.width;
          buf.pendingJpegHeight = pkt.height;
        } else {
          // Defer updating buf.width / buf.height / buf.isJpegFrame until async bitmap commit,
          // and pass pkt.pixels directly into Blob without overwriting any prior Gray8 pixels.
          this.kickJpegDecode(buf, pkt.pixels, reqLen, pkt.width, pkt.height);
        }
      } else if (
        pkt.width > 0 &&
        pkt.height > 0 &&
        reqLen === pkt.width * pkt.height
      ) {
        // Bump generation and clear decodeInFlight so any in-flight JPEG createImageBitmap
        // is discarded and closed on resolution instead of clobbering this newer Gray8 frame.
        buf.generation += 1;
        buf.decodeInFlight = false;
        buf.pendingJpegLength = 0;
        if (buf.bitmap) {
          try {
            buf.bitmap.close();
          } catch {
            // Ignore close errors
          }
          buf.bitmap = null;
          buf.bitmapWidth = 0;
          buf.bitmapHeight = 0;
        }
        buf.isJpegFrame = false;
        if (reqLen > buf.pixelCapacity) {
          buf.pixels = new Uint8Array(reqLen);
          buf.pixelCapacity = reqLen;
        }
        buf.pixels.set(pkt.pixels, 0);
        buf.pixelLength = reqLen;
        buf.width = pkt.width;
        buf.height = pkt.height;
        buf.pixelVersion += 1;
      }
    }

    buf.cameraName = pkt.meta.camera_name;
    buf.sourceWidth = pkt.sourceWidth;
    buf.sourceHeight = pkt.sourceHeight;
    buf.isThumb = pkt.isThumb;
    buf.estimatedBitrateKbps = pkt.meta.estimated_bitrate_kbps;
    buf.actualFps = pkt.meta.actual_fps;
    buf.latencyMs = pkt.meta.latency_ms;
    const normalizedStatus = normalizeCameraStatus(
      pkt.meta.status,
      true,
      pkt.meta.os_fault,
      pkt.meta.frame_age_ms,
    );
    buf.status = normalizedStatus;
    buf.osFault = pkt.meta.os_fault;
    buf.identifyActive = pkt.meta.identify_active;
    buf.calibratedForResolution = pkt.meta.calibrated_for_resolution;
    buf.serverFrameAgeMs = pkt.meta.frame_age_ms;

    // Only refresh local monotonic receive timestamp when a genuinely NEW frame arrives
    // and the camera isn't already flagged stale/disconnected by the server.
    const incomingSeq = pkt.meta.result.sequence;
    const isFreshSequence =
      (incomingSeq !== buf.sequence || buf.lastPacketLocalMs === 0) &&
      pkt.meta.os_fault === 'none' &&
      normalizedStatus !== 'disconnected' &&
      normalizedStatus !== 'fault' &&
      normalizedStatus !== 'stale' &&
      pkt.meta.frame_age_ms < STALE_FRAME_THRESHOLD_MS;
    if (isFreshSequence) {
      buf.lastPacketLocalMs = nowMs;
      buf.sequence = incomingSeq;
    }

    this.lastUpdateLocalMs = nowMs;
    buf.result = pkt.meta.result;

    if (this.fusionAgeAtReceiptMs === null && pkt.meta.fusion) {
      this.latestFusion = pkt.meta.fusion;
      this.lastFusionLocalMs = nowMs;
    }
    if (this.fusionAgeAtReceiptMs === null && pkt.meta.truth) {
      this.latestTruth = pkt.meta.truth;
    }
    if (pkt.meta.total_bandwidth_kbps !== undefined) {
      this.latestTotalBandwidthKbps = pkt.meta.total_bandwidth_kbps;
    }

    this.scheduleThrottledUiNotify();
  }

  /** Direct mutable lookup for requestAnimationFrame Canvas renderers. */
  getCameraBuffer(stableKey: string): CameraFrameBuffer | undefined {
    return this.buffers.get(stableKey);
  }

  /** Direct high-rate fusion lookup for FieldCanvas rAF rendering. */
  getLatestFusion(): FusionState | null {
    return this.latestFusion ?? this.snapshot?.fusion ?? null;
  }

  /** Direct high-rate ground truth lookup for FieldCanvas rAF rendering. */
  getLatestTruth(): Pose2d | undefined {
    return this.latestTruth ?? this.latestFusion?.truth ?? this.snapshot?.fusion?.truth;
  }

  /** Computes monotonic milliseconds since last server state/packet/heartbeat update. */
  computedLastUpdateAgeMs(nowMs = performance.now()): number | null {
    if (this.lastUpdateLocalMs === null) return null;
    return Math.max(0, nowMs - this.lastUpdateLocalMs);
  }

  /** The synchronized solve can select a different frame than the preview. */
  computedCameraPoseAgeMs(key: string, frameAgeMs: number, nowMs = performance.now()): number {
    return this.fusionAgeAtReceiptMs === null
      ? this.computedFrameAgeMs(key, nowMs)
      : frameAgeMs + Math.max(0, nowMs - this.lastFusionLocalMs);
  }

  /** Computes monotonic fused pose age in milliseconds for FieldCanvas staleness veil. */
  computedFusionAgeMs(nowMs = performance.now()): number {
    const fusion = this.getLatestFusion();
    if (!fusion || !fusion.valid) return 0;

    if (this.fusionAgeAtReceiptMs !== null) {
      return this.fusionAgeAtReceiptMs + Math.max(0, nowMs - this.lastFusionLocalMs);
    }

    const keys = fusion.contributing_camera_keys;
    if (keys && keys.length > 0 && this.snapshot) {
      let minAge = Infinity;
      for (const k of keys) {
        const age = this.computedFrameAgeMs(k, nowMs);
        if (age < minAge) minAge = age;
      }
      if (Number.isFinite(minAge)) {
        if (this.connectionState === 'reconnecting' || this.connectionState === 'disconnected') {
          const sinceUpdate = this.lastFusionLocalMs > 0 ? Math.max(0, nowMs - this.lastFusionLocalMs) : 0;
          return Math.max(minAge, sinceUpdate);
        }
        return minAge;
      }
    }

    if (this.lastFusionLocalMs > 0) {
      return Math.max(0, nowMs - this.lastFusionLocalMs);
    }
    return 0;
  }

  /**
   * Computes live monotonic frame age in milliseconds.
   * Ticks up immediately in requestAnimationFrame if frames freeze or WS drops,
   * so a frozen camera can NEVER appear live. Never ratchets snapshot age upward.
   */
  computedFrameAgeMs(stableKey: string, nowMs = performance.now()): number {
    const camState = this.snapshot?.cameras.find((c) => c.stable_key === stableKey);
    if (camState && !camState.enabled) {
      return 0;
    }

    const sinceSnap =
      this.lastSnapshotLocalMs > 0
        ? Math.max(0, nowMs - this.lastSnapshotLocalMs)
        : 0;

    // When video streaming is intentionally paused (stream.enabled === false), VIS2 frames
    // stop on purpose; rely on server-reported detection frame_age_ms while connected.
    if (
      camState &&
      camState.stream?.enabled === false &&
      this.connectionState !== 'reconnecting' &&
      this.connectionState !== 'disconnected'
    ) {
      if (this.lastSnapshotLocalMs > 0 && sinceSnap > PAUSED_STREAM_SNAPSHOT_STALE_MS) {
        return camState.frame_age_ms + sinceSnap;
      }
      return camState.frame_age_ms;
    }

    const buf = this.buffers.get(stableKey);
    if (buf && buf.lastPacketLocalMs > 0) {
      const localElapsed = Math.max(0, nowMs - buf.lastPacketLocalMs);
      const packetAge = buf.serverFrameAgeMs + localElapsed;
      if (
        camState &&
        this.lastSnapshotLocalMs > buf.lastPacketLocalMs &&
        (camState.os_fault !== 'none' ||
          camState.status === 'disconnected' ||
          camState.status === 'stale')
      ) {
        return Math.max(packetAge, camState.frame_age_ms + sinceSnap);
      }
      return packetAge;
    }

    if (camState) {
      if (
        camState.os_fault !== 'none' ||
        camState.status === 'disconnected' ||
        camState.status === 'stale' ||
        this.connectionState === 'reconnecting' ||
        this.connectionState === 'disconnected'
      ) {
        return camState.frame_age_ms + sinceSnap;
      }
      return camState.frame_age_ms;
    }

    return 0;
  }

  /**
   * True when this browser's video is late but the server still vouches for the camera.
   * Video shares a capped bandwidth budget across browsers, so late frames alone say nothing
   * about capture or pose fusion. Without current server evidence the camera counts as stale.
   */
  isVideoDelayed(stableKey: string, nowMs = performance.now()): boolean {
    if (this.connectionState !== 'connected' || this.lastSnapshotLocalMs <= 0) return false;
    const cam = this.snapshot?.cameras.find((c) => c.stable_key === stableKey);
    const buf = this.buffers.get(stableKey);
    if (!cam || !cam.enabled || cam.stream?.enabled === false) return false;
    if (!buf || buf.lastPacketLocalMs <= 0) return false;
    const serverReportsHealthy =
      cam.os_fault === 'none' &&
      cam.status !== 'stale' &&
      cam.status !== 'disconnected' &&
      cam.status !== 'fault' &&
      cam.status !== 'unknown' &&
      cam.frame_age_ms <= STALE_FRAME_THRESHOLD_MS &&
      buf.serverFrameAgeMs <= STALE_FRAME_THRESHOLD_MS;
    if (!serverReportsHealthy) return false;
    const sinceSnapMs = Math.max(0, nowMs - this.lastSnapshotLocalMs);
    const evidenceIsCurrent =
      sinceSnapMs <= SERVER_STATE_PUSH_INTERVAL_MS ||
      (this.lastSnapshotLocalMs > buf.lastPacketLocalMs &&
        sinceSnapMs <= PAUSED_STREAM_SNAPSHOT_STALE_MS);
    return (
      evidenceIsCurrent &&
      this.computedFrameAgeMs(stableKey, nowMs) > this.staleThresholdMsForCamera(stableKey)
    );
  }

  /**
   * Returns the staleness threshold (ms) appropriate for a camera's active VIS2 stream role.
   * Primary full-rate streams use STALE_FRAME_THRESHOLD_MS (500 ms), whereas intentionally
   * throttled thumbnail previews (Overview, Match, background cameras) allow THUMB_STALE_THRESHOLD_MS
   * (2000 ms) so pacing jitter never flashes false "Stream Stale / Frozen" alerts on healthy cameras.
   * Drops back to STALE_FRAME_THRESHOLD_MS immediately whenever the server reports a camera stall/fault
   * or the live WebSocket link disconnects.
   */
  staleThresholdMsForCamera(stableKey: string): number {
    if (
      this.connectionState === 'reconnecting' ||
      this.connectionState === 'disconnected'
    ) {
      return STALE_FRAME_THRESHOLD_MS;
    }
    const camState = this.snapshot?.cameras.find((c) => c.stable_key === stableKey);
    if (
      camState &&
      (camState.os_fault !== 'none' ||
        camState.status === 'stale' ||
        camState.status === 'disconnected' ||
        camState.status === 'fault' ||
        camState.frame_age_ms > STALE_FRAME_THRESHOLD_MS ||
        camState.stream?.enabled === false)
    ) {
      return STALE_FRAME_THRESHOLD_MS;
    }

    const buf = this.buffers.get(stableKey);
    const isThumbStream =
      Boolean(buf?.isThumb) ||
      this.activeView !== 'detail' ||
      this.selectedCameraKey !== stableKey;
    const maxFps = camState?.stream?.max_fps;
    const fpsAllowanceMs =
      typeof maxFps === 'number' && Number.isFinite(maxFps) && maxFps > 0
        ? Math.ceil((MS_PER_S / maxFps) * 2.5)
        : 0;
    const baseThreshold = isThumbStream
      ? THUMB_STALE_THRESHOLD_MS
      : STALE_FRAME_THRESHOLD_MS;
    return Math.max(baseThreshold, fpsAllowanceMs);
  }

  private async runAction<T>(fn: (transport: VisionTransport) => Promise<T>): Promise<T | null> {
    if (!this.transport) {
      this.recordError(new Error('Vision transport is not started.'));
      return null;
    }
    try {
      const hadError =
        this.lastError !== null ||
        this.lastErrorLocked ||
        this.lastErrorStatus !== null ||
        this.lastErrorCode !== null;
      this.lastError = null;
      this.lastErrorLocked = false;
      this.lastErrorStatus = null;
      this.lastErrorCode = null;
      if (hadError) {
        this.notifyListenersImmediate();
      }
      return await fn(this.transport);
    } catch (err) {
      this.recordError(err);
      return null;
    }
  }

  refreshState(): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.refreshState());
  }

  rescanCameras(): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.rescanCameras());
  }

  async deleteCamera(stableKey: string): Promise<AppSnapshot | null> {
    const snap = await this.runAction((t) => t.deleteCamera(stableKey));
    if (snap) {
      const buf = this.buffers.get(stableKey);
      if (buf) {
        this.disposeCameraBuffer(buf);
        this.buffers.delete(stableKey);
      }
    }
    return snap;
  }

  clearOfflineCameras(): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.clearOfflineCameras());
  }

  updateCameraConfig(
    stableKey: string,
    patch: CameraConfigPatch,
  ): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateCameraConfig(stableKey, patch));
  }

  identifyCamera(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.identifyCamera(stableKey));
  }

  clearCameraQuarantine(
    stableKey: string,
  ): Promise<QuarantineClearResponse | null> {
    return this.runAction(async (t) => {
      if (!t.clearCameraQuarantine) {
        throw new TransportError(400, 'Camera quarantine clearing is not supported by this transport.', false);
      }
      return t.clearCameraQuarantine(stableKey);
    });
  }

  async rebindCamera(
    sourceKey: string,
    targetStableKey: string,
    includeCalibrations = true,
  ): Promise<CameraRebindResponse | null> {
    const res = await this.runAction(async (t) => {
      if (!t.rebindCamera) {
        throw new TransportError(
          400,
          'Camera rebinding is not supported by this transport.',
          false,
        );
      }
      return t.rebindCamera(sourceKey, targetStableKey, includeCalibrations);
    });
    if (res?.ok && res.action === 'moved' && this.selectedCameraKey === sourceKey) {
      this.selectedCameraKey = res.target_stable_key;
      this.transport?.setStreamSelection(this.selectedCameraKey, this.activeView);
      this.notifyListenersImmediate();
    }
    return res;
  }

  startLatencyCalibration(
    stableKey: string,
  ): Promise<LatencyCalibrationStartResponse | null> {
    return this.runAction(async (t) => {
      if (!t.startLatencyCalibration) {
        throw new TransportError(400, 'Latency calibration is not supported by this transport.', false);
      }
      return t.startLatencyCalibration(stableKey);
    });
  }

  finishLatencyCalibration(
    stableKey: string,
    apply: boolean,
  ): Promise<LatencyCalibrationFinishResponse | null> {
    return this.runAction(async (t) => {
      if (!t.finishLatencyCalibration) {
        throw new TransportError(400, 'Latency calibration is not supported by this transport.', false);
      }
      return t.finishLatencyCalibration(stableKey, apply);
    });
  }

  cancelLatencyCalibration(
    stableKey: string,
  ): Promise<LatencyCalibrationCancelResponse | null> {
    return this.runAction(async (t) => {
      if (!t.cancelLatencyCalibration) {
        throw new TransportError(400, 'Latency calibration is not supported by this transport.', false);
      }
      return t.cancelLatencyCalibration(stableKey);
    });
  }

  copyCameraSettings(
    targetKey: string,
    request: CopyFromCameraRequest,
  ): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.copyCameraSettings(targetKey, request));
  }

  captureSnapshot(stableKey: string): Promise<SnapshotCaptureResponse | null> {
    return this.runAction((t) => t.captureSnapshot(stableKey));
  }

  calibrateStart(
    stableKey: string,
    opts?: CalibrationStartRequest,
  ): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.calibrateStart(stableKey, opts));
  }

  async calibrateCapture(stableKey: string): Promise<CalibrationCaptureOutcome> {
    if (!this.transport) {
      const err = new Error('Vision transport is not started.');
      this.recordError(err);
      return {
        accepted: false,
        snapshot: null,
        rejectionMessage: err.message,
        rejectionKind: null,
        blocking: true,
      };
    }
    try {
      const snap = await this.transport.calibrateCapture(stableKey);
      this.clearError();
      return {
        accepted: true,
        snapshot: snap,
        rejectionMessage: null,
        rejectionKind: null,
        blocking: false,
      };
    } catch (err) {
      const classified = classifyCalibrationCaptureError(err);
      if (classified.blocking) {
        this.recordError(err);
      }
      return {
        accepted: false,
        snapshot: null,
        rejectionMessage: classified.message,
        rejectionKind: classified.kind,
        blocking: classified.blocking,
      };
    }
  }

  calibrateSolve(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.calibrateSolve(stableKey));
  }

  calibrateCancel(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.calibrateCancel(stableKey));
  }

  async deleteCalibrationSample(
    stableKey: string,
    sampleId: number,
  ): Promise<DeleteCalibrationSampleResponse | null> {
    const res = await this.runAction((t) =>
      t.deleteCalibrationSample(stableKey, sampleId),
    );
    if (res?.ok && res.calibration && this.snapshot) {
      const updatedCameras = this.snapshot.cameras.map((cam) =>
        cam.stable_key === stableKey
          ? {...cam, calibration_session: res.calibration}
          : cam,
      );
      this.snapshot = {...this.snapshot, cameras: updatedCameras};
      this.notifyListenersImmediate();
    }
    return res;
  }

  exportCalibrationJson(
    stableKey: string,
    format: CalibrationIoFormat,
    width?: number,
    height?: number,
  ): Promise<Record<string, unknown> | null> {
    return this.runAction((t) =>
      t.exportCalibrationJson(stableKey, format, width, height),
    );
  }

  async importCalibrationJson(
    stableKey: string,
    format: CalibrationImportFormat,
    data: unknown,
  ): Promise<ImportCalibrationResponse | null> {
    const res = await this.runAction((t) =>
      t.importCalibrationJson(stableKey, format, data),
    );
    if (res?.ok && res.calibration_record && this.snapshot) {
      const updatedCameras = this.snapshot.cameras.map((cam) => {
        if (cam.stable_key !== stableKey) return cam;
        const activeResKey =
          cam.active_calibration_key ||
          `${cam.negotiated_mode.width || cam.requested_mode.width}x${cam.negotiated_mode.height || cam.requested_mode.height}`;
        const matchesActive = res.resolution === activeResKey;
        return {
          ...cam,
          calibrations: {
            ...cam.calibrations,
            [res.resolution]: res.calibration_record,
          },
          ...(matchesActive
            ? {
                calibrated_for_resolution: true,
                active_calibration_key: res.resolution,
              }
            : {}),
        };
      });
      this.snapshot = {
        ...this.snapshot,
        unsaved_changes: false,
        cameras: updatedCameras,
      };
      this.notifyListenersImmediate();
      if (this.transport?.mode === 'live') {
        void this.transport.refreshState().catch(() => {
          // Next state poll/WS push will synchronize full server snapshot
        });
      }
    }
    return res;
  }

  saveConfig(): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.saveConfig());
  }

  exportConfig(): Promise<Record<string, unknown> | null> {
    return this.runAction((t) => t.exportConfig());
  }

  importConfig(config: Record<string, unknown>): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.importConfig(config));
  }

  setMatchLock(
    locked: boolean,
    opts?: {unlockToken?: string; confirm?: boolean},
  ): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.setMatchLock(locked, opts));
  }

  updateNt4(patch: Nt4ConfigPatch): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateNt4(patch));
  }

  updateTalos(patch: TalosConfigPatch): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateTalos(patch));
  }

  updateFusion(patch: FusionConfigPatch): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateFusion(patch));
  }

  async setFmsStreamPolicy(
    policy: FmsStreamPolicy,
  ): Promise<FmsStreamPolicyResponse | null> {
    const res = await this.runAction(async (t) => {
      if (typeof t.setFmsStreamPolicy !== 'function') {
        throw new TransportError(
          0,
          'FMS match video policy is not supported by this transport.',
          false,
        );
      }
      return t.setFmsStreamPolicy(policy);
    });
    if (res && this.snapshot) {
      const nextPolicy = normalizeFmsStreamPolicy(res.fms_stream_policy);
      const nextActive = resolveFmsStreamActiveMode(res);
      this.snapshot = {
        ...this.snapshot,
        fms_stream_policy: nextPolicy,
        fms_stream_mode_active: nextActive,
        stream_shed_for_fms: nextActive === 'shed',
      };
      this.notifyListenersImmediate();
    }
    return res;
  }

  setFieldLayout(request: FieldLayoutRequest): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.setFieldLayout(request));
  }

  triggerFaultScenario(
    scenario: FaultScenarioId,
    cameraKey?: string,
  ): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.triggerFaultScenario(scenario, cameraKey));
  }

  listRecordings(): Promise<RecordedEntry[] | null> {
    return this.runAction((t) => t.listRecordings());
  }

  async refreshModels(): Promise<MlCapabilities | null> {
    const caps = await this.runAction((t) => t.listModels());
    if (caps && this.snapshot) {
      const normalized = normalizeMlCapabilities(caps) ?? caps;
      this.snapshot = {
        ...this.snapshot,
        ml_capabilities: normalized,
      };
      this.notifyListenersImmediate();
      return normalized;
    }
    return caps;
  }

  async uploadModel(file: File): Promise<MlModelUploadResponse | null> {
    const res = await this.runAction((t) => t.uploadModel(file));
    if (res && this.snapshot) {
      const prev = this.snapshot.ml_capabilities;
      const updatedCaps = normalizeMlCapabilities({
        models_dir: prev?.models_dir ?? '',
        runtimes: prev?.runtimes ?? [],
        compute_units: prev?.compute_units ?? [
          'all',
          'cpu_and_ne',
          'cpu_and_gpu',
          'cpu_only',
        ],
        models: Array.isArray(res.models) ? res.models : prev?.models ?? [],
      });
      if (updatedCaps) {
        this.snapshot = {
          ...this.snapshot,
          ml_capabilities: updatedCaps,
        };
        this.notifyListenersImmediate();
      }
    }
    return res;
  }

  getCachedFieldMeshGlb(activeMeshName: string): ArrayBuffer | null {
    if (!activeMeshName || this.cachedFieldGlbName !== activeMeshName) {
      return null;
    }
    return this.cachedFieldGlbBuffer;
  }

  getFieldMeshSeq(): number {
    return this.fieldMeshSeq;
  }

  subscribeFieldMesh(listener: () => void): () => void {
    this.fieldMeshListeners.add(listener);
    return () => {
      this.fieldMeshListeners.delete(listener);
    };
  }

  async fetchActiveFieldMeshGlb(activeMeshName: string): Promise<ArrayBuffer | null> {
    if (!activeMeshName) {
      if (this.cachedFieldGlbName !== null) {
        this.clearFieldMeshCache();
      }
      return null;
    }
    if (this.cachedFieldGlbName === activeMeshName && this.cachedFieldGlbBuffer) {
      return this.cachedFieldGlbBuffer;
    }
    const transport = this.transport;
    if (!transport || typeof transport.fetchActiveFieldMeshGlb !== 'function') {
      return null;
    }
    if (this.fieldGlbInFlightName === activeMeshName) {
      return this.cachedFieldGlbName === activeMeshName ? this.cachedFieldGlbBuffer : null;
    }
    this.fieldGlbInFlightName = activeMeshName;
    const attachSeq = this.transportAttachSeq;
    try {
      const buf = await transport.fetchActiveFieldMeshGlb();
      if (this.transport !== transport || this.transportAttachSeq !== attachSeq) {
        return null;
      }
      this.cachedFieldGlbName = activeMeshName;
      this.cachedFieldGlbBuffer = buf;
      this.notifyFieldMeshListeners();
      return buf;
    } catch {
      return null;
    } finally {
      if (this.fieldGlbInFlightName === activeMeshName) {
        this.fieldGlbInFlightName = null;
      }
    }
  }

  async refreshFieldMeshes(): Promise<Field3dState | null> {
    const state = await this.runAction((t) => t.listFieldMeshes());
    if (state && this.snapshot) {
      const normalized = normalizeField3dState(state) ?? state;
      this.snapshot = {
        ...this.snapshot,
        field_3d: normalized,
      };
      this.notifyListenersImmediate();
      return normalized;
    }
    return state;
  }

  async uploadFieldMesh(
    file: File,
    activate = true,
  ): Promise<FieldMeshUploadResponse | null> {
    const res = await this.runAction((t) => t.uploadFieldMesh(file, activate));
    if (res) {
      this.clearFieldMeshCache();
      if (this.snapshot) {
        this.snapshot = {
          ...this.snapshot,
          field_3d: res.field_3d,
        };
        this.notifyListenersImmediate();
      }
    }
    return res;
  }

  async selectFieldMesh(mesh: string): Promise<Field3dState | null> {
    const state = await this.runAction((t) => t.selectFieldMesh(mesh));
    if (state) {
      if (this.cachedFieldGlbName !== state.active_mesh) {
        this.clearFieldMeshCache();
      }
      if (this.snapshot) {
        this.snapshot = {
          ...this.snapshot,
          field_3d: state,
        };
        this.notifyListenersImmediate();
      }
    }
    return state;
  }

  private applyCatalogUpdate(assets: CatalogAssetStatus[]): void {
    const prevCatalog = this.snapshot?.asset_catalog;
    if (this.snapshot) {
      this.snapshot = {
        ...this.snapshot,
        asset_catalog: assets,
      };
      this.notifyListenersImmediate();
    }
    if (!prevCatalog) return;
    let modelCompleted = false;
    let fieldCompleted = false;
    for (const nextAsset of assets) {
      if (!nextAsset.installed || nextAsset.state !== 'installed') continue;
      const prevAsset = prevCatalog.find((a) => a.id === nextAsset.id);
      if (!prevAsset || !prevAsset.installed || prevAsset.state === 'downloading') {
        if (nextAsset.target_dir === 'fields') {
          fieldCompleted = true;
        } else {
          modelCompleted = true;
        }
      }
    }
    if (modelCompleted && this.transport) {
      void this.refreshModels();
    }
    if (fieldCompleted && this.transport) {
      this.clearFieldMeshCache();
      void this.refreshFieldMeshes();
    }
  }

  async refreshAssetCatalog(): Promise<CatalogAssetStatus[] | null> {
    const assets = await this.runAction(async (t) => {
      if (typeof t.listAssetCatalog !== 'function') return [];
      return t.listAssetCatalog();
    });
    if (assets) {
      this.applyCatalogUpdate(assets);
    }
    return assets;
  }

  async downloadCatalogAsset(id: string): Promise<CatalogDownloadResponse | null> {
    const res = await this.runAction(async (t) => {
      if (typeof t.downloadCatalogAsset !== 'function') {
        throw new TransportError(0, 'Catalog downloads are not supported by this transport.', false);
      }
      return t.downloadCatalogAsset(id);
    });
    if (res) {
      this.applyCatalogUpdate(res.assets);
    }
    return res;
  }

  async syncDefaultCatalogAssets(): Promise<CatalogDownloadResponse | null> {
    const res = await this.runAction(async (t) => {
      if (typeof t.syncDefaultCatalogAssets !== 'function') {
        throw new TransportError(0, 'Catalog sync is not supported by this transport.', false);
      }
      return t.syncDefaultCatalogAssets();
    });
    if (res) {
      this.applyCatalogUpdate(res.assets);
    }
    return res;
  }

  getSlamGrid(): SlamGridData | null {
    return this.latestSlamGrid;
  }

  getSlamCloud(): SlamCloudData | null {
    return this.latestSlamCloud;
  }

  getSlamBufferSeq(): number {
    return this.slamBufferSeq;
  }

  subscribeSlam(listener: () => void): () => void {
    this.slamListeners.add(listener);
    return () => {
      this.slamListeners.delete(listener);
    };
  }

  async fetchSlamGrid(): Promise<SlamGridData | null> {
    const transport = this.transport;
    if (!transport || typeof transport.fetchSlamGrid !== 'function') return null;
    if (this.slamGridInFlight) return this.latestSlamGrid;
    this.slamGridInFlight = true;
    const attachSeq = this.transportAttachSeq;
    try {
      const grid = await transport.fetchSlamGrid();
      if (this.transport !== transport || this.transportAttachSeq !== attachSeq) {
        return null;
      }
      this.latestSlamGrid = grid;
      this.notifySlamListeners();
      return grid;
    } catch {
      // Background polling failures are silent so transient network glitches never spam the error banner.
      return null;
    } finally {
      this.slamGridInFlight = false;
    }
  }

  async fetchSlamCloud(): Promise<SlamCloudData | null> {
    const transport = this.transport;
    if (!transport || typeof transport.fetchSlamCloud !== 'function') return null;
    if (this.slamCloudInFlight) return this.latestSlamCloud;
    this.slamCloudInFlight = true;
    const attachSeq = this.transportAttachSeq;
    try {
      const cloud = await transport.fetchSlamCloud();
      if (this.transport !== transport || this.transportAttachSeq !== attachSeq) {
        return null;
      }
      this.latestSlamCloud = cloud;
      this.notifySlamListeners();
      return cloud;
    } catch {
      // Background polling failures are silent so transient network glitches never spam the error banner.
      return null;
    } finally {
      this.slamCloudInFlight = false;
    }
  }

  async resetSlamMap(): Promise<SlamSummary | null> {
    const summary = await this.runAction((t) => t.resetSlamMap());
    if (summary) {
      this.clearSlamBuffers();
      if (this.snapshot) {
        const prev = this.snapshot.slam;
        const merged = normalizeSlamSummary({
          ...summary,
          has_depth_pipeline:
            summary.enabled_depth_cameras.length > 0
              ? summary.has_depth_pipeline
              : prev?.has_depth_pipeline ?? summary.has_depth_pipeline,
          enabled_depth_cameras:
            summary.enabled_depth_cameras.length > 0
              ? summary.enabled_depth_cameras
              : prev?.enabled_depth_cameras ?? [],
        });
        this.snapshot = {
          ...this.snapshot,
          ...(merged ? {slam: merged} : {}),
        };
        this.notifyListenersImmediate();
      }
    }
    return summary;
  }

  async updateSlamConfig(patch: SlamMapConfigPatch): Promise<SlamSummary | null> {
    const summary = await this.runAction((t) => t.updateSlamConfig(patch));
    if (summary && this.snapshot) {
      const prev = this.snapshot.slam;
      const merged = normalizeSlamSummary({
        ...summary,
        has_depth_pipeline:
          summary.enabled_depth_cameras.length > 0
            ? summary.has_depth_pipeline
            : prev?.has_depth_pipeline ?? summary.has_depth_pipeline,
        enabled_depth_cameras:
          summary.enabled_depth_cameras.length > 0
            ? summary.enabled_depth_cameras
            : prev?.enabled_depth_cameras ?? [],
      });
      this.snapshot = {
        ...this.snapshot,
        ...(merged ? {slam: merged} : {}),
      };
      this.notifyListenersImmediate();
    }
    return summary;
  }

  async deleteRecording(filename: string): Promise<boolean> {
    const res = await this.runAction(async (t) => {
      await t.deleteRecording(filename);
      return true;
    });
    return res === true;
  }

  recordingDownloadUrl(imageUrlOrFilename: string): string {
    if (this.transport) {
      return this.transport.recordingDownloadUrl(imageUrlOrFilename);
    }
    const trimmed = imageUrlOrFilename.trim();
    if (!trimmed) return '';
    if (/^(?:https?:|data:|blob:)/i.test(trimmed) || trimmed.startsWith('/')) {
      return trimmed;
    }
    return `/api/recordings/${encodeURIComponent(trimmed)}`;
  }

  listMatches(): Promise<MatchListResponse | null> {
    return this.runAction(async (t) => {
      if (typeof t.listMatches !== 'function') {
        return {
          matches: [],
          disk_used_bytes: 0,
          max_disk_bytes: 0,
          active_match_id: '',
        };
      }
      return t.listMatches();
    });
  }

  getMatchTelemetry(matchId: string): Promise<MatchTelemetryResponse | null> {
    return this.runAction(async (t) => {
      if (typeof t.getMatchTelemetry !== 'function') {
        return {match_id: matchId, samples: []};
      }
      return t.getMatchTelemetry(matchId);
    });
  }

  getMatchOverlays(matchId: string): Promise<MatchOverlaysResponse | null> {
    return this.runAction(async (t) => {
      if (typeof t.getMatchOverlays !== 'function') {
        return {match_id: matchId, cameras: {}};
      }
      return t.getMatchOverlays(matchId);
    });
  }

  async startMatchRecording(label?: string): Promise<MatchStartStopResponse | null> {
    const res = await this.runAction(async (t) => {
      if (typeof t.startMatchRecording !== 'function') {
        throw new TransportError(
          0,
          'Match video recording is not supported by this transport.',
          false,
        );
      }
      return t.startMatchRecording(label);
    });
    if (res?.match_recording && this.snapshot) {
      this.snapshot = {
        ...this.snapshot,
        match_recording: res.match_recording,
      };
      this.notifyListenersImmediate();
    }
    return res;
  }

  async stopMatchRecording(): Promise<MatchStartStopResponse | null> {
    const res = await this.runAction(async (t) => {
      if (typeof t.stopMatchRecording !== 'function') {
        throw new TransportError(
          0,
          'Match video recording is not supported by this transport.',
          false,
        );
      }
      return t.stopMatchRecording();
    });
    if (res?.match_recording && this.snapshot) {
      this.snapshot = {
        ...this.snapshot,
        match_recording: res.match_recording,
      };
      this.notifyListenersImmediate();
    }
    return res;
  }

  updateMatchRecordingConfig(
    patch: MatchRecordingConfigPatch,
  ): Promise<AppSnapshot | null> {
    return this.runAction(async (t) => {
      if (typeof t.updateMatchRecordingConfig !== 'function') {
        throw new TransportError(
          0,
          'Match recording configuration is not supported by this transport.',
          false,
        );
      }
      return t.updateMatchRecordingConfig(patch);
    });
  }

  async deleteMatch(matchId: string): Promise<boolean> {
    const res = await this.runAction(async (t) => {
      if (typeof t.deleteMatch !== 'function') {
        throw new TransportError(
          0,
          'Deleting match recordings is not supported by this transport.',
          false,
        );
      }
      await t.deleteMatch(matchId);
      return true;
    });
    return res === true;
  }

  getMatchVideoUrl(matchIdOrUrl: string, filename?: string): string {
    if (this.transport && typeof this.transport.getMatchVideoUrl === 'function') {
      return this.transport.getMatchVideoUrl(matchIdOrUrl, filename);
    }
    const trimmed = matchIdOrUrl.trim();
    if (!trimmed) return '';
    if (/^(?:https?:|data:|blob:)/i.test(trimmed) || trimmed.startsWith('/')) {
      return trimmed;
    }
    if (filename && filename.trim()) {
      return `/api/matches/${encodeURIComponent(trimmed)}/video/${encodeURIComponent(filename.trim())}`;
    }
    return `/api/matches/${encodeURIComponent(trimmed)}`;
  }

  getServerHost(): string {
    if (this.transport?.getServerHost) {
      return this.transport.getServerHost();
    }
    if (typeof window !== 'undefined' && window.location?.host) {
      return window.location.host;
    }
    return '';
  }
}

export function createVisionStore(options?: VisionStoreOptions): VisionStore {
  return new VisionStore(options);
}

/** Shared singleton store used across the dashboard. */
export const visionStore = new VisionStore();

/**
 * React hook returning the throttled (immediate on state/config change) UI snapshot.
 * High-rate video pixels never enter React state.
 */
export function useVisionSnapshot(store: VisionStore = visionStore): VisionUiState {
  return useSyncExternalStore(store.subscribe, store.getUiState, store.getUiState);
}

/** Returns the mutable VisionStore for direct requestAnimationFrame Canvas rendering. */
export function useVisionStore(): VisionStore {
  return visionStore;
}
