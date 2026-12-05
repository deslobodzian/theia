import {useSyncExternalStore} from 'react';
import {ReplayVisionTransport} from '../mock/replayTransport';
import {
  LiveVisionTransport,
  TransportError,
  type LiveTransportOptions,
  type VisionTransport,
} from '../protocol/visionClient';
import type {
  AppSnapshot,
  CalibrationStartRequest,
  CameraConfigPatch,
  CameraOsFault,
  CameraState,
  CameraStatus,
  ConnectionState,
  CopyFromCameraRequest,
  FaultScenarioId,
  FieldLayoutRequest,
  FrameResult,
  FusionConfigPatch,
  FusionState,
  Nt4ConfigPatch,
  Pose2d,
  RecordedEntry,
  SnapshotCaptureResponse,
  StreamViewMode,
  TransportMode,
  Vis2Packet,
} from '../types';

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
  selectedCameraKey: string | null;
  activeView: StreamViewMode;
  isMatchLocked: boolean;
  /** Monotonic counter bumped on ~6 Hz telemetry refresh or immediate state change */
  revision: number;
}

export interface VisionStoreOptions {
  initialMode?: TransportMode;
  liveOptions?: LiveTransportOptions;
  /** Throttle interval in ms for low-rate React telemetry updates (default 165ms ≈ 6 Hz). */
  uiThrottleMs?: number;
  createLiveTransport?: () => VisionTransport;
  createReplayTransport?: () => VisionTransport;
}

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
  private readonly uiThrottleMs: number;
  private readonly createLive: () => VisionTransport;
  private readonly createReplay: () => VisionTransport;

  private transport: VisionTransport | null = null;
  private started = false;
  private transportMode: TransportMode;
  private connectionState: ConnectionState = 'disconnected';
  private snapshot: AppSnapshot | null = null;
  private lastSnapshotLocalMs = 0;
  private lastError: string | null = null;
  private lastErrorLocked = false;
  private selectedCameraKey: string | null = null;
  private activeView: StreamViewMode = 'overview';
  private revision = 0;

  /** High-rate frame buffers — strictly outside React state! */
  private readonly buffers = new Map<string, CameraFrameBuffer>();
  /** High-rate latest fusion & truth — read directly by fieldCanvas in rAF! */
  private latestFusion: FusionState | null = null;
  private latestTruth: Pose2d | undefined = undefined;
  private latestTotalBandwidthKbps: number | null = null;

  private readonly listeners = new Set<() => void>();
  private throttleTimer: number | null = null;
  private staleWatchTimer: number | null = null;
  private lastUiNotifyMs = 0;
  private pendingPacketUiSync = false;

  private cachedUiState: VisionUiState;

  constructor(options: VisionStoreOptions = {}) {
    this.uiThrottleMs = options.uiThrottleMs ?? 165;
    this.transportMode = options.initialMode ?? detectInitialModeFromUrl();
    this.createLive =
      options.createLiveTransport ??
      (() => new LiveVisionTransport(options.liveOptions));
    this.createReplay =
      options.createReplayTransport ?? (() => new ReplayVisionTransport());

    this.cachedUiState = this.buildUiState();
  }

  private buildUiState(): VisionUiState {
    return {
      snapshot: this.snapshot,
      connectionState: this.connectionState,
      transportMode: this.transportMode,
      lastError: this.lastError,
      lastErrorLocked: this.lastErrorLocked,
      selectedCameraKey: this.selectedCameraKey,
      activeView: this.activeView,
      isMatchLocked: Boolean(this.snapshot?.match_lock),
      revision: this.revision,
    };
  }

  private notifyListenersImmediate(): void {
    if (this.throttleTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.throttleTimer);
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
    const delay = Math.max(0, this.uiThrottleMs - elapsed);

    const flush = () => {
      this.throttleTimer = null;
      if (!this.pendingPacketUiSync) return;
      this.pendingPacketUiSync = false;
      this.mergeHighRateTelemetryIntoSnapshot();
      this.notifyListenersImmediate();
    };

    if (delay === 0 || typeof window === 'undefined') {
      flush();
    } else {
      this.throttleTimer = window.setTimeout(flush, delay);
    }
  }

  /**
   * Projects lightweight telemetry (FPS, latency, detections, fusion) from mutable buffers
   * into the throttled UI snapshot at ~6 Hz. Pixel arrays are NEVER placed in React state.
   */
  private mergeHighRateTelemetryIntoSnapshot(nowMs = performance.now()): void {
    if (!this.snapshot) return;
    let changed = false;
    const updatedCameras: CameraState[] = this.snapshot.cameras.map((cam) => {
      const buf = this.buffers.get(cam.stable_key);
      const liveAge = this.computedFrameAgeMs(cam.stable_key, nowMs);
      if (!buf || !buf.result) {
        if (Math.abs(liveAge - cam.frame_age_ms) >= 150) {
          changed = true;
          return {
            ...cam,
            frame_age_ms: liveAge,
            status:
              cam.enabled && cam.os_fault === 'none' && cam.status !== 'disconnected' && liveAge > 500
                ? 'stale'
                : cam.status,
          };
        }
        return cam;
      }
      changed = true;
      const effectiveStatus =
        cam.enabled &&
        cam.os_fault === 'none' &&
        cam.status !== 'disconnected' &&
        liveAge > 500
          ? 'stale'
          : cam.status;
      return {
        ...cam,
        status: effectiveStatus,
        actual_fps: buf.actualFps > 0 ? buf.actualFps : cam.actual_fps,
        latency_ms: buf.latencyMs > 0 ? buf.latencyMs : cam.latency_ms,
        frame_age_ms: liveAge,
        estimated_bitrate_kbps: liveAge > 500 ? 0 : buf.estimatedBitrateKbps,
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

  /** Subscribe for React useSyncExternalStore (fires at <= ~6 Hz for frames, immediate for config/state). */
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
    if (typeof window !== 'undefined' && this.staleWatchTimer === null) {
      // Lightweight 500ms watchdog ensures HUD frame ages still tick up if ALL packets halt.
      this.staleWatchTimer = window.setInterval(() => {
        if (!this.snapshot) return;
        const now = performance.now();
        const needsTick = this.snapshot.cameras.some((cam) => {
          if (!cam.enabled) return false;
          const age = this.computedFrameAgeMs(cam.stable_key, now);
          return age > 500 && Math.abs(age - cam.frame_age_ms) >= 200;
        });
        if (needsTick) {
          this.mergeHighRateTelemetryIntoSnapshot(now);
          this.notifyListenersImmediate();
        }
      }, 500);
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
    if (this.throttleTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.throttleTimer);
      this.throttleTimer = null;
    }
    if (this.staleWatchTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(this.staleWatchTimer);
      this.staleWatchTimer = null;
    }
    this.transport?.stop();
    this.transport = null;
    this.disposeAllBuffers();
  }

  setTransportMode(mode: TransportMode): void {
    if (this.transportMode === mode && this.transport) return;
    this.transportMode = mode;
    this.lastError = null;
    this.lastErrorLocked = false;
    this.disposeAllBuffers();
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

  private attachTransport(mode: TransportMode): void {
    this.transport?.stop();
    const t = mode === 'replay' ? this.createReplay() : this.createLive();
    this.transport = t;
    t.setStreamSelection(this.selectedCameraKey, this.activeView);
    t.start({
      onSnapshot: (snap) => this.applySnapshot(snap),
      onPacket: (pkt) => this.ingestPacket(pkt),
      onConnectionChange: (state) => {
        if (this.connectionState !== state) {
          this.connectionState = state;
          this.notifyListenersImmediate();
        }
      },
      onError: (err) => this.recordError(err),
    });
    this.notifyListenersImmediate();
  }

  setStreamSelection(stableKey: string | null, view: StreamViewMode): void {
    const changed =
      this.selectedCameraKey !== stableKey || this.activeView !== view;
    this.selectedCameraKey = stableKey;
    this.activeView = view;
    this.transport?.setStreamSelection(stableKey, view);
    if (changed) {
      this.notifyListenersImmediate();
    }
  }

  clearError(): void {
    if (this.lastError !== null || this.lastErrorLocked) {
      this.lastError = null;
      this.lastErrorLocked = false;
      this.notifyListenersImmediate();
    }
  }

  private recordError(err: unknown): void {
    if (err instanceof TransportError) {
      this.lastError = err.message;
      this.lastErrorLocked = err.locked;
    } else if (err instanceof Error) {
      this.lastError = err.message;
      this.lastErrorLocked = false;
    } else {
      this.lastError = String(err);
      this.lastErrorLocked = false;
    }
    this.notifyListenersImmediate();
  }

  /** Applies an authoritative AppSnapshot immediately (config, match lock, faults, health). */
  applySnapshot(snap: AppSnapshot, nowMs = performance.now()): void {
    this.snapshot = snap;
    this.lastSnapshotLocalMs = nowMs;
    if (snap.fusion) {
      this.latestFusion = snap.fusion;
      if (snap.fusion.truth) {
        this.latestTruth = snap.fusion.truth;
      }
    }
    this.latestTotalBandwidthKbps = snap.bandwidth_kbps;

    // Ensure selectedCameraKey always points to a valid stable_key when cameras exist.
    if (snap.cameras.length > 0) {
      const stillExists =
        this.selectedCameraKey !== null &&
        snap.cameras.some((c) => c.stable_key === this.selectedCameraKey);
      if (!stillExists) {
        this.selectedCameraKey = snap.cameras[0].stable_key;
        this.transport?.setStreamSelection(this.selectedCameraKey, this.activeView);
      }
    }

    // Dispose buffers for any cameras removed from the snapshot (e.g. deleted offline camera).
    const activeKeys = new Set(snap.cameras.map((c) => c.stable_key));
    for (const [key, buf] of this.buffers.entries()) {
      if (!activeKeys.has(key)) {
        this.disposeCameraBuffer(buf);
        this.buffers.delete(key);
      }
    }

    // Sync server-known fault/status metadata into existing buffers so frozen cameras show immediately.
    for (const cam of snap.cameras) {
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
          cam.frame_age_ms < 500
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
   * Zero React allocations on the hot path; throttles UI metadata updates to ~6 Hz.
   */
  ingestPacket(pkt: Vis2Packet, nowMs = performance.now()): void {
    const key = pkt.meta.stable_key;
    let buf = this.buffers.get(key);
    const reqLen = pkt.pixels.byteLength;

    if (!buf) {
      const initialCap = pkt.isJpeg ? Math.max(reqLen, 32768) : Math.max(reqLen, 320 * 180);
      buf = {
        stableKey: key,
        cameraName: pkt.meta.camera_name,
        width: pkt.width,
        height: pkt.height,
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
        buf.isJpegFrame = true;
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
          if (reqLen > buf.pixelCapacity) {
            buf.pixels = new Uint8Array(reqLen);
            buf.pixelCapacity = reqLen;
          }
          buf.pixels.set(pkt.pixels, 0);
          buf.pixelLength = reqLen;
          buf.width = pkt.width;
          buf.height = pkt.height;
          this.kickJpegDecode(buf, buf.pixels, reqLen, pkt.width, pkt.height);
        }
      } else {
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
        buf.pendingJpegLength = 0;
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
    buf.status = pkt.meta.status;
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
      pkt.meta.status !== 'disconnected' &&
      pkt.meta.frame_age_ms < 500;
    if (isFreshSequence) {
      buf.lastPacketLocalMs = nowMs;
      buf.sequence = incomingSeq;
    }

    buf.result = pkt.meta.result;

    if (pkt.meta.fusion) {
      this.latestFusion = pkt.meta.fusion;
    }
    if (pkt.meta.truth) {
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

  /**
   * Computes live monotonic frame age in milliseconds.
   * Ticks up immediately in requestAnimationFrame if frames freeze or WS drops,
   * so a frozen camera can NEVER appear live.
   */
  computedFrameAgeMs(stableKey: string, nowMs = performance.now()): number {
    const camState = this.snapshot?.cameras.find((c) => c.stable_key === stableKey);
    if (camState && !camState.enabled) {
      return 0;
    }

    // When video streaming is intentionally paused (stream.enabled === false), VIS2 frames
    // stop on purpose; rely on server-reported detection frame_age_ms while connected.
    if (
      camState &&
      camState.stream?.enabled === false &&
      this.connectionState !== 'reconnecting' &&
      this.connectionState !== 'disconnected'
    ) {
      return camState.frame_age_ms;
    }

    const buf = this.buffers.get(stableKey);
    if (buf && buf.lastPacketLocalMs > 0) {
      const localElapsed = Math.max(0, nowMs - buf.lastPacketLocalMs);
      const serverAge = Math.max(buf.serverFrameAgeMs, camState?.frame_age_ms ?? 0);
      return Math.max(localElapsed, serverAge);
    }

    if (camState) {
      const sinceSnap =
        this.lastSnapshotLocalMs > 0
          ? Math.max(0, nowMs - this.lastSnapshotLocalMs)
          : 0;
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

  private async runAction<T>(fn: (transport: VisionTransport) => Promise<T>): Promise<T | null> {
    if (!this.transport) {
      this.recordError(new Error('Vision transport is not started.'));
      return null;
    }
    try {
      this.lastError = null;
      this.lastErrorLocked = false;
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

  updateCameraConfig(
    stableKey: string,
    patch: CameraConfigPatch,
  ): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateCameraConfig(stableKey, patch));
  }

  identifyCamera(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.identifyCamera(stableKey));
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

  calibrateCapture(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.calibrateCapture(stableKey));
  }

  calibrateSolve(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.calibrateSolve(stableKey));
  }

  calibrateCancel(stableKey: string): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.calibrateCancel(stableKey));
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

  setMatchLock(locked: boolean): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.setMatchLock(locked));
  }

  updateNt4(patch: Nt4ConfigPatch): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateNt4(patch));
  }

  updateFusion(patch: FusionConfigPatch): Promise<AppSnapshot | null> {
    return this.runAction((t) => t.updateFusion(patch));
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

  async deleteRecording(filename: string): Promise<boolean> {
    const res = await this.runAction(async (t) => {
      await t.deleteRecording(filename);
      return true;
    });
    return res === true;
  }

  recordingDownloadUrl(filename: string): string {
    if (this.transport) {
      return this.transport.recordingDownloadUrl(filename);
    }
    return `/api/recordings/${encodeURIComponent(filename)}`;
  }
}

export function createVisionStore(options?: VisionStoreOptions): VisionStore {
  return new VisionStore(options);
}

/** Shared singleton store used across the dashboard. */
export const visionStore = new VisionStore();

/**
 * React hook returning the throttled (~6 Hz + immediate on state/config change) UI snapshot.
 * High-rate video pixels never enter React state.
 */
export function useVisionSnapshot(store: VisionStore = visionStore): VisionUiState {
  return useSyncExternalStore(store.subscribe, store.getUiState, store.getUiState);
}

/** Returns the mutable VisionStore for direct requestAnimationFrame Canvas rendering. */
export function useVisionStore(): VisionStore {
  return visionStore;
}
