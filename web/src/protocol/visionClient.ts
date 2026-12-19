import {
  decodeVis2Packet,
  isFusionState,
  DEFAULT_HTTP_PORT,
  DEG_TO_RAD,
  MAX_FIELD_MESH_UPLOAD_BYTES,
  MAX_MODEL_UPLOAD_BYTES,
  normalizeAssetCatalog,
  normalizeCatalogAssetStatus,
  normalizeField3dState,
  normalizeMatchListResponse,
  normalizeMatchManifest,
  normalizeMatchOverlaysResponse,
  normalizeMatchRecordingStatus,
  normalizeMatchTelemetryResponse,
  normalizeMlCapabilities,
  normalizeSlamSummary,
  RAD_TO_DEG,
  type AppSnapshot,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationStartRequest,
  type CameraConfigPatch,
  type CameraRebindResponse,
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
  type FusionConfigPatch,
  type FusionState,
  type ImportCalibrationResponse,
  type LatencyCalibrationCancelResponse,
  type LatencyCalibrationFinishResponse,
  type LatencyCalibrationStartResponse,
  type MatchDeleteResponse,
  type MatchListResponse,
  type MatchManifest,
  type MatchOverlaysResponse,
  type MatchRecordingConfigPatch,
  type MatchStartStopResponse,
  type MatchTelemetryResponse,
  type MlCapabilities,
  type MlModelUploadResponse,
  type Nt4ConfigPatch,
  type QuarantineClearResponse,
  type RecordedEntry,
  type SlamCloudData,
  type SlamGridData,
  type SlamMapConfigPatch,
  type SlamSummary,
  type SnapshotCaptureResponse,
  type StreamViewMode,
  type TalosConfigPatch,
  type Vis2Packet,
} from '../types';
import {normalizeSlamGridPayload, parseSlamCloudBinary} from './slamBinary';

// HTTP status codes handled specifically by vision_server REST API.
const HTTP_STATUS_NO_CONTENT = 204;
const HTTP_STATUS_CLIENT_ERROR_MIN = 400;
const HTTP_STATUS_BAD_REQUEST = 400;
const HTTP_STATUS_FORBIDDEN = 403;
const HTTP_STATUS_NOT_FOUND = 404;
const HTTP_STATUS_PAYLOAD_TOO_LARGE = 413;
const HTTP_STATUS_UNPROCESSABLE = 422;
const HTTP_STATUS_LOCKED = 423;

// Default WebSocket reconnect, polling, and silence watchdog timers.
const DEFAULT_MIN_BACKOFF_MS = 250; // Initial exponential reconnect backoff
const DEFAULT_MAX_BACKOFF_MS = 5000; // Cap on exponential reconnect backoff
const DEFAULT_STATE_POLL_MS = 2500; // Background /api/state refresh cadence
const DEFAULT_REQUEST_TIMEOUT_MS = 5000; // AbortController timeout per HTTP call
const LONG_REQUEST_TIMEOUT_MS = 30_000; // Extended timeout for calibration solve, config import, and USB rescan
const MODEL_UPLOAD_TIMEOUT_MS = 120_000; // Extended timeout for binary ML model uploads (up to 256 MiB)
const BYTES_PER_MIB = 1024 * 1024;
const DEFAULT_WS_SILENCE_TIMEOUT_MS = 2000; // Open-socket silence threshold before reconnect
const WS_SILENCE_CHECK_INTERVAL_MS = 500; // Watchdog interval checking last WS activity
const WS_POLL_PAUSE_MULTIPLIER = 2; // Pause fallback GET /api/state while WS activity <= 2 * statePollMs

export class TransportError extends Error {
  readonly status: number;
  readonly locked: boolean;
  readonly code?: string;

  constructor(
    status: number,
    message: string,
    locked = status === HTTP_STATUS_LOCKED,
    code?: string,
  ) {
    super(message);
    this.name = 'TransportError';
    this.status = status;
    this.locked = locked;
    this.code = code;
  }
}

export interface VisionTransportCallbacks {
  onSnapshot: (snapshot: AppSnapshot) => void;
  onPacket: (packet: Vis2Packet) => void;
  onFusion?: (fusion: FusionState, ageMs: number, localMs: number) => void;
  onConnectionChange: (state: ConnectionState) => void;
  onLinkActivity?: (localMs: number) => void;
  onError?: (error: Error) => void;
}

export interface VisionTransport {
  readonly mode: 'live' | 'replay';
  start(callbacks: VisionTransportCallbacks): void;
  stop(): void;
  setStreamSelection(stableKey: string | null, view: StreamViewMode): void;

  refreshState(): Promise<AppSnapshot>;
  rescanCameras(): Promise<AppSnapshot>;
  deleteCamera(stableKey: string): Promise<AppSnapshot>;
  clearOfflineCameras(): Promise<AppSnapshot>;
  updateCameraConfig(
    stableKey: string,
    patch: CameraConfigPatch,
  ): Promise<AppSnapshot>;
  identifyCamera(stableKey: string): Promise<AppSnapshot>;
  rebindCamera?(
    sourceKey: string,
    targetStableKey: string,
    includeCalibrations?: boolean,
  ): Promise<CameraRebindResponse>;
  clearCameraQuarantine?(stableKey: string): Promise<QuarantineClearResponse>;
  startLatencyCalibration?(stableKey: string): Promise<LatencyCalibrationStartResponse>;
  finishLatencyCalibration?(
    stableKey: string,
    apply: boolean,
  ): Promise<LatencyCalibrationFinishResponse>;
  cancelLatencyCalibration?(stableKey: string): Promise<LatencyCalibrationCancelResponse>;
  copyCameraSettings(
    targetKey: string,
    request: CopyFromCameraRequest,
  ): Promise<AppSnapshot>;
  captureSnapshot(stableKey: string): Promise<SnapshotCaptureResponse>;

  calibrateStart(
    stableKey: string,
    opts?: CalibrationStartRequest,
  ): Promise<AppSnapshot>;
  calibrateCapture(stableKey: string): Promise<AppSnapshot>;
  calibrateSolve(stableKey: string): Promise<AppSnapshot>;
  calibrateCancel(stableKey: string): Promise<AppSnapshot>;
  deleteCalibrationSample(
    cameraKey: string,
    sampleId: number,
  ): Promise<DeleteCalibrationSampleResponse>;
  exportCalibrationJson(
    cameraKey: string,
    format: CalibrationIoFormat,
    width?: number,
    height?: number,
  ): Promise<Record<string, unknown>>;
  importCalibrationJson(
    cameraKey: string,
    format: CalibrationImportFormat,
    data: unknown,
  ): Promise<ImportCalibrationResponse>;

  saveConfig(): Promise<AppSnapshot>;
  exportConfig(): Promise<Record<string, unknown>>;
  importConfig(config: Record<string, unknown>): Promise<AppSnapshot>;
  setMatchLock(
    locked: boolean,
    opts?: {unlockToken?: string; confirm?: boolean},
  ): Promise<AppSnapshot>;

  updateNt4(patch: Nt4ConfigPatch): Promise<AppSnapshot>;
  updateTalos(patch: TalosConfigPatch): Promise<AppSnapshot>;
  updateFusion(patch: FusionConfigPatch): Promise<AppSnapshot>;
  setFmsStreamPolicy?(policy: FmsStreamPolicy): Promise<FmsStreamPolicyResponse>;
  setFieldLayout(request: FieldLayoutRequest): Promise<AppSnapshot>;
  triggerFaultScenario(
    scenario: FaultScenarioId,
    cameraKey?: string,
  ): Promise<AppSnapshot>;
  listRecordings(): Promise<RecordedEntry[]>;
  deleteRecording(filename: string): Promise<void>;
  recordingDownloadUrl(imageUrlOrFilename: string): string;
  listMatches?(): Promise<MatchListResponse>;
  getMatch?(matchId: string): Promise<MatchManifest>;
  getMatchTelemetry?(matchId: string): Promise<MatchTelemetryResponse>;
  getMatchOverlays?(matchId: string): Promise<MatchOverlaysResponse>;
  startMatchRecording?(label?: string): Promise<MatchStartStopResponse>;
  stopMatchRecording?(): Promise<MatchStartStopResponse>;
  updateMatchRecordingConfig?(patch: MatchRecordingConfigPatch): Promise<AppSnapshot>;
  deleteMatch?(matchId: string): Promise<MatchDeleteResponse>;
  getMatchVideoUrl?(matchIdOrUrl: string, filename?: string): string;
  listModels(): Promise<MlCapabilities>;
  uploadModel(file: File): Promise<MlModelUploadResponse>;
  listFieldMeshes(): Promise<Field3dState>;
  fetchActiveFieldMeshGlb(): Promise<ArrayBuffer | null>;
  uploadFieldMesh(file: File, activate?: boolean): Promise<FieldMeshUploadResponse>;
  selectFieldMesh(mesh: string): Promise<Field3dState>;
  listAssetCatalog?(): Promise<CatalogAssetStatus[]>;
  downloadCatalogAsset?(id: string): Promise<CatalogDownloadResponse>;
  syncDefaultCatalogAssets?(): Promise<CatalogDownloadResponse>;
  fetchSlamGrid(): Promise<SlamGridData>;
  fetchSlamCloud(): Promise<SlamCloudData>;
  resetSlamMap(): Promise<SlamSummary>;
  updateSlamConfig(patch: SlamMapConfigPatch): Promise<SlamSummary>;
  getServerHost?(): string;
}

export interface LiveTransportOptions {
  /** Base HTTP origin (defaults to current window origin). */
  httpBaseUrl?: string;
  /** WebSocket URL (defaults to ws(s)://<host>/ws). */
  wsUrl?: string;
  /** Minimum reconnect backoff in ms (default 250). */
  minBackoffMs?: number;
  /** Maximum reconnect backoff in ms (default 5000). */
  maxBackoffMs?: number;
  /** Background state refresh poll interval in ms (default 2500). */
  statePollMs?: number;
  /** HTTP request timeout in ms (default 5000). */
  requestTimeoutMs?: number;
  /** WebSocket silence timeout in ms before declaring reconnecting (default 2000). */
  wsSilenceTimeoutMs?: number;
}

/**
 * Production HTTP REST + auto-reconnecting WebSocket transport for the
 * Mac mini vision_server. Recovers seamlessly after reboot or cable pull
 * without requiring a browser page reload.
 */
export class LiveVisionTransport implements VisionTransport {
  readonly mode = 'live' as const;

  private readonly httpBaseUrl: string;
  private readonly wsUrlOverride?: string;
  private readonly minBackoffMs: number;
  private readonly maxBackoffMs: number;
  private readonly statePollMs: number;
  private readonly requestTimeoutMs: number;
  private readonly wsSilenceTimeoutMs: number;

  private callbacks: VisionTransportCallbacks | null = null;
  private ws: WebSocket | null = null;
  private stopped = true;
  private backoffMs: number;
  private reconnectTimer: number | null = null;
  private pollTimer: number | null = null;
  private wsWatchTimer: number | null = null;
  private lastWsActivityMs = 0;
  private pollInFlight = false;
  private hasConnectedOnce = false;
  private hasReceivedSnapshot = false;

  private selectedCameraKey: string | null = null;
  private viewMode: StreamViewMode = 'overview';

  constructor(options: LiveTransportOptions = {}) {
    this.httpBaseUrl = (options.httpBaseUrl ?? '').replace(/\/+$/, '');
    this.wsUrlOverride = options.wsUrl;
    this.minBackoffMs = options.minBackoffMs ?? DEFAULT_MIN_BACKOFF_MS;
    this.maxBackoffMs = options.maxBackoffMs ?? DEFAULT_MAX_BACKOFF_MS;
    this.statePollMs = options.statePollMs ?? DEFAULT_STATE_POLL_MS;
    this.requestTimeoutMs = options.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    this.wsSilenceTimeoutMs = options.wsSilenceTimeoutMs ?? DEFAULT_WS_SILENCE_TIMEOUT_MS;
    this.backoffMs = this.minBackoffMs;
  }

  start(callbacks: VisionTransportCallbacks): void {
    this.stop();
    this.callbacks = callbacks;
    this.stopped = false;
    this.backoffMs = this.minBackoffMs;
    this.hasConnectedOnce = false;
    this.hasReceivedSnapshot = false;
    this.lastWsActivityMs = performance.now();

    this.callbacks.onConnectionChange('connecting');
    void this.pollStateQuietly();
    this.connectWebSocket();

    if (this.statePollMs > 0) {
      this.pollTimer = globalThis.setInterval(() => {
        if (this.shouldSkipPeriodicStatePoll()) return;
        void this.pollStateQuietly();
      }, this.statePollMs);
    }
    if (this.wsSilenceTimeoutMs > 0) {
      this.wsWatchTimer = globalThis.setInterval(() => {
        this.checkWsSilence();
      }, WS_SILENCE_CHECK_INTERVAL_MS);
    }
  }

  stop(): void {
    this.stopped = true;
    if (this.reconnectTimer !== null) {
      globalThis.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.pollTimer !== null) {
      globalThis.clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
    if (this.wsWatchTimer !== null) {
      globalThis.clearInterval(this.wsWatchTimer);
      this.wsWatchTimer = null;
    }
    if (this.ws) {
      const sock = this.ws;
      this.ws = null;
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      try {
        sock.close();
      } catch {
        // Ignore close errors during teardown
      }
    }
    this.callbacks?.onConnectionChange('disconnected');
    this.callbacks = null;
    this.hasReceivedSnapshot = false;
  }

  setStreamSelection(stableKey: string | null, view: StreamViewMode): void {
    const changed =
      this.selectedCameraKey !== stableKey || this.viewMode !== view;
    this.selectedCameraKey = stableKey;
    this.viewMode = view;
    if (changed) {
      this.sendStreamSelection();
    }
  }

  private resolveWsUrl(): string {
    if (this.wsUrlOverride) return this.wsUrlOverride;
    if (this.httpBaseUrl) {
      const wsBase = this.httpBaseUrl.replace(/^http/i, 'ws');
      return `${wsBase}/ws`;
    }
    if (typeof window !== 'undefined') {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      return `${proto}//${window.location.host}/ws`;
    }
    return `ws://127.0.0.1:${DEFAULT_HTTP_PORT}/ws`;
  }

  private sendStreamSelection(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    try {
      this.ws.send(
        JSON.stringify({
          select_camera: this.selectedCameraKey ?? '',
          view: this.viewMode,
        }),
      );
    } catch {
      // Socket may be closing; next open will resend selection.
    }
  }

  private connectWebSocket(): void {
    if (this.stopped || typeof WebSocket === 'undefined') return;
    const url = this.resolveWsUrl();
    let sock: WebSocket;
    try {
      sock = new WebSocket(url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    sock.binaryType = 'arraybuffer';
    this.ws = sock;

    sock.onopen = () => {
      if (this.stopped || this.ws !== sock) return;
      this.backoffMs = this.minBackoffMs;
      this.hasConnectedOnce = true;
      const now = performance.now();
      this.lastWsActivityMs = now;
      this.callbacks?.onLinkActivity?.(now);
      this.callbacks?.onConnectionChange('connected');
      this.sendStreamSelection();
      void this.pollStateQuietly();
    };

    sock.onmessage = (ev: MessageEvent) => {
      if (this.stopped || this.ws !== sock) return;
      const now = performance.now();
      this.lastWsActivityMs = now;
      if (ev.data instanceof ArrayBuffer) {
        const pkt = decodeVis2Packet(ev.data);
        if (pkt) {
          this.callbacks?.onLinkActivity?.(now);
          this.callbacks?.onPacket(pkt);
        }
        return;
      }
      if (typeof ev.data === 'string') {
        try {
          const raw = JSON.parse(ev.data) as unknown;
          if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
            return;
          }
          const msg = raw as {
            type?: string;
            timestamp_ms?: number;
            age_ms?: number;
            fusion?: unknown;
            snapshot?: AppSnapshot;
          };
          if (msg.type === 'heartbeat') {
            this.callbacks?.onLinkActivity?.(now);
          } else if (
            msg.type === 'fusion' && typeof msg.age_ms === 'number' &&
            Number.isFinite(msg.age_ms) && msg.age_ms >= 0 && isFusionState(msg.fusion)
          ) {
            this.callbacks?.onFusion?.(msg.fusion, msg.age_ms, now);
          } else if (msg.type === 'state' && msg.snapshot && typeof msg.snapshot === 'object') {
            this.hasReceivedSnapshot = true;
            this.callbacks?.onLinkActivity?.(now);
            this.callbacks?.onSnapshot(msg.snapshot);
          }
        } catch {
          // Ignore malformed control frame
        }
      }
    };

    sock.onerror = () => {
      // onclose handles reconnect scheduling
    };

    sock.onclose = () => {
      if (this.ws === sock) {
        this.ws = null;
      }
      if (this.stopped) return;
      this.callbacks?.onConnectionChange(
        this.hasConnectedOnce ? 'reconnecting' : 'connecting',
      );
      this.scheduleReconnect();
    };
  }

  checkWsSilence(nowMs = performance.now()): boolean {
    if (this.stopped || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    if (nowMs - this.lastWsActivityMs <= this.wsSilenceTimeoutMs) {
      return false;
    }
    const sock = this.ws;
    this.ws = null;
    sock.onopen = null;
    sock.onmessage = null;
    sock.onerror = null;
    sock.onclose = null;
    try {
      sock.close();
    } catch {
      // Ignore close errors on dead socket
    }
    this.callbacks?.onConnectionChange('reconnecting');
    this.scheduleReconnect();
    return true;
  }

  private scheduleReconnect(): void {
    if (this.stopped || this.reconnectTimer !== null) return;
    const delay = this.backoffMs;
    this.backoffMs = Math.min(this.maxBackoffMs, this.backoffMs * 2);
    this.reconnectTimer = globalThis.setTimeout(() => {
      this.reconnectTimer = null;
      this.connectWebSocket();
    }, delay);
  }

  /**
   * Returns true while the WebSocket is OPEN and has seen traffic within
   * 2 * statePollMs, so periodic fallback GET /api/state polling can pause.
   */
  shouldSkipPeriodicStatePoll(nowMs = performance.now()): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    return nowMs - this.lastWsActivityMs <= WS_POLL_PAUSE_MULTIPLIER * this.statePollMs;
  }

  getServerHost(): string {
    if (this.httpBaseUrl) {
      try {
        return new URL(this.httpBaseUrl).host;
      } catch {
        return this.httpBaseUrl.replace(/^https?:\/\//i, '');
      }
    }
    if (typeof window !== 'undefined' && window.location?.host) {
      return window.location.host;
    }
    return `127.0.0.1:${DEFAULT_HTTP_PORT}`;
  }

  private async pollStateQuietly(): Promise<void> {
    if (this.stopped || this.pollInFlight) return;
    this.pollInFlight = true;
    try {
      const snap = await this.requestJson<AppSnapshot>('GET', '/api/state');
      if (!this.stopped) {
        this.hasReceivedSnapshot = true;
        this.callbacks?.onSnapshot(snap);
      }
    } catch (err) {
      if (this.stopped) return;
      // Surface explicit HTTP rejections (e.g. 403 forbidden Host header) immediately, and
      // surface initial connection failures before the first snapshot arrives so the startup
      // screen is diagnosable. Once connected, suppress transient network errors during
      // reboot/reconnect because the WebSocket reconnecting banner already handles them.
      if (
        err instanceof TransportError &&
        (err.status >= HTTP_STATUS_CLIENT_ERROR_MIN || !this.hasReceivedSnapshot)
      ) {
        this.callbacks?.onError?.(err);
      }
    } finally {
      this.pollInFlight = false;
    }
  }

  private async parseHttpError(res: Response): Promise<TransportError> {
    let detail = `${res.status} ${res.statusText}`;
    let rawCode: string | undefined;
    let locked = res.status === HTTP_STATUS_LOCKED;
    try {
      const errJson = (await res.json()) as {
        error?: string;
        match_lock?: boolean;
      };
      if (errJson.error) {
        rawCode = errJson.error;
        detail = errJson.error;
      }
      if (errJson.match_lock) locked = true;
    } catch {
      // Non-JSON error body
    }
    if (res.status === HTTP_STATUS_FORBIDDEN) {
      if (detail === 'unlock_token_required') {
        detail =
          'Match Lock change rejected (403): remote Match Lock changes require a provisioned unlock token (or use localhost/SSH).';
      } else if (detail === 'invalid_unlock_token') {
        detail = 'Match Lock change rejected (403): invalid unlock token.';
      } else if (detail === 'confirm_unlock_required') {
        detail = 'Unlock rejected (403): explicit unlock confirmation is required.';
      } else if (detail.toLowerCase().includes('forbidden host')) {
        detail = `Host header rejected (403): ${detail}. Connect using the Mac mini IP address, localhost, or its configured .local hostname.`;
      }
    }
    if (locked && !detail.toLowerCase().includes('lock')) {
      detail = `Match Lock is active — unlock before changing settings (${detail}).`;
    }
    return new TransportError(res.status, detail, locked, rawCode);
  }

  private async requestJson<T>(
    method: 'GET' | 'POST' | 'DELETE',
    path: string,
    body?: unknown,
    options?: {timeoutMs?: number},
  ): Promise<T> {
    const url = `${this.httpBaseUrl}${path}`;
    const timeoutMs = options?.timeoutMs ?? this.requestTimeoutMs;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && timeoutMs > 0
        ? globalThis.setTimeout(() => controller.abort(), timeoutMs)
        : null;

    const init: RequestInit = {
      method,
      cache: 'no-store',
      ...(controller ? {signal: controller.signal} : {}),
    };
    if (body !== undefined) {
      init.headers = {'Content-Type': 'application/json'};
      init.body = JSON.stringify(body);
    }

    let res: Response;
    try {
      res = await fetch(url, init);
    } catch (err) {
      const isTimeout = err instanceof Error && err.name === 'AbortError';
      const msg = isTimeout
        ? `Vision server request timed out after ${timeoutMs} ms`
        : err instanceof Error
          ? `Vision server unreachable: ${err.message}`
          : 'Vision server unreachable';
      throw new TransportError(0, msg, false);
    } finally {
      if (timeoutId !== null) {
        globalThis.clearTimeout(timeoutId);
      }
    }

    if (!res.ok) {
      throw await this.parseHttpError(res);
    }

    if (res.status === HTTP_STATUS_NO_CONTENT) {
      return undefined as T;
    }
    const text = await res.text();
    if (!text.trim()) {
      return undefined as T;
    }
    return JSON.parse(text) as T;
  }

  private camPath(stableKey: string, suffix: string): string {
    return `/api/cameras/${encodeURIComponent(stableKey)}${suffix}`;
  }

  async refreshState(): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('GET', '/api/state');
    this.hasReceivedSnapshot = true;
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async rescanCameras(): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      '/api/cameras/rescan',
      {},
      {timeoutMs: LONG_REQUEST_TIMEOUT_MS},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async deleteCamera(stableKey: string): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'DELETE',
      this.camPath(stableKey, ''),
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async clearOfflineCameras(): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'DELETE',
      '/api/cameras/offline',
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async updateCameraConfig(
    stableKey: string,
    patch: CameraConfigPatch,
  ): Promise<AppSnapshot> {
    // Normalize extrinsics so both radians and degrees are always consistent.
    const payload: CameraConfigPatch = {...patch};
    if (patch.extrinsics) {
      const e = {...patch.extrinsics};
      if (e.roll_deg !== undefined && e.roll_rad === undefined) e.roll_rad = e.roll_deg * DEG_TO_RAD;
      if (e.pitch_deg !== undefined && e.pitch_rad === undefined) e.pitch_rad = e.pitch_deg * DEG_TO_RAD;
      if (e.yaw_deg !== undefined && e.yaw_rad === undefined) e.yaw_rad = e.yaw_deg * DEG_TO_RAD;
      if (e.roll_rad !== undefined && e.roll_deg === undefined) e.roll_deg = e.roll_rad * RAD_TO_DEG;
      if (e.pitch_rad !== undefined && e.pitch_deg === undefined) e.pitch_deg = e.pitch_rad * RAD_TO_DEG;
      if (e.yaw_rad !== undefined && e.yaw_deg === undefined) e.yaw_deg = e.yaw_rad * RAD_TO_DEG;
      payload.extrinsics = e;
    }
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(stableKey, '/config'),
      payload,
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async identifyCamera(stableKey: string): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(stableKey, '/identify'),
      {},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async clearCameraQuarantine(stableKey: string): Promise<QuarantineClearResponse> {
    const res = await this.requestJson<QuarantineClearResponse>(
      'POST',
      this.camPath(stableKey, '/quarantine/clear'),
      {},
    );
    try {
      await this.refreshState();
    } catch {
      // Snapshot refresh is best-effort after quarantine clear succeeds.
    }
    return res;
  }

  async rebindCamera(
    sourceKey: string,
    targetStableKey: string,
    includeCalibrations = true,
  ): Promise<CameraRebindResponse> {
    const res = await this.requestJson<CameraRebindResponse>(
      'POST',
      this.camPath(sourceKey, '/rebind'),
      {
        target_stable_key: targetStableKey,
        include_calibrations: includeCalibrations,
      },
    );
    try {
      await this.refreshState();
    } catch {
      // Best-effort snapshot refresh after rebind succeeds.
    }
    return res;
  }

  async startLatencyCalibration(
    stableKey: string,
  ): Promise<LatencyCalibrationStartResponse> {
    const res = await this.requestJson<LatencyCalibrationStartResponse>(
      'POST',
      this.camPath(stableKey, '/latency-calibration/start'),
      {},
    );
    try {
      await this.refreshState();
    } catch {
      // Best-effort refresh so latency_calibration.active updates immediately.
    }
    return res;
  }

  async finishLatencyCalibration(
    stableKey: string,
    apply: boolean,
  ): Promise<LatencyCalibrationFinishResponse> {
    const url = `${this.httpBaseUrl}${this.camPath(stableKey, '/latency-calibration/finish')}`;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && this.requestTimeoutMs > 0
        ? globalThis.setTimeout(() => controller.abort(), this.requestTimeoutMs)
        : null;
    let res: Response;
    try {
      res = await fetch(url, {
        method: 'POST',
        cache: 'no-store',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({apply}),
        ...(controller ? {signal: controller.signal} : {}),
      });
    } catch (err) {
      const isTimeout = err instanceof Error && err.name === 'AbortError';
      const msg = isTimeout
        ? `Vision server request timed out after ${this.requestTimeoutMs} ms`
        : err instanceof Error
          ? `Vision server unreachable: ${err.message}`
          : 'Vision server unreachable';
      throw new TransportError(0, msg, false);
    } finally {
      if (timeoutId !== null) {
        globalThis.clearTimeout(timeoutId);
      }
    }

    if (res.status === HTTP_STATUS_UNPROCESSABLE) {
      let body: Partial<LatencyCalibrationFinishResponse> = {};
      try {
        body = (await res.json()) as Partial<LatencyCalibrationFinishResponse>;
      } catch {
        // Non-JSON 422 body
      }
      try {
        await this.refreshState();
      } catch {
        // Best-effort refresh
      }
      return {
        ok: false,
        stable_key: body.stable_key ?? stableKey,
        error:
          typeof body.error === 'string' && body.error
            ? body.error
            : 'Spin test did not meet calibration quality requirements.',
        ...(typeof body.sample_count === 'number'
          ? {sample_count: body.sample_count}
          : {}),
        ...(typeof body.peak_omega_deg_s === 'number'
          ? {peak_omega_deg_s: body.peak_omega_deg_s}
          : {}),
        ...(typeof body.r_squared === 'number' ? {r_squared: body.r_squared} : {}),
      };
    }

    if (!res.ok) {
      throw await this.parseHttpError(res);
    }

    const parsed = (await res.json()) as LatencyCalibrationFinishResponse;
    try {
      await this.refreshState();
    } catch {
      // Best-effort refresh so updated latency_offset_ms and active=false appear immediately.
    }
    return parsed;
  }

  async cancelLatencyCalibration(
    stableKey: string,
  ): Promise<LatencyCalibrationCancelResponse> {
    const res = await this.requestJson<LatencyCalibrationCancelResponse>(
      'POST',
      this.camPath(stableKey, '/latency-calibration/cancel'),
      {},
    );
    try {
      await this.refreshState();
    } catch {
      // Best-effort refresh so latency_calibration.active flips back to false.
    }
    return res;
  }

  async copyCameraSettings(
    targetKey: string,
    request: CopyFromCameraRequest,
  ): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(targetKey, '/copy-from'),
      request,
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async captureSnapshot(stableKey: string): Promise<SnapshotCaptureResponse> {
    return this.requestJson<SnapshotCaptureResponse>(
      'POST',
      this.camPath(stableKey, '/snapshot'),
      {},
    );
  }

  async calibrateStart(
    stableKey: string,
    opts?: CalibrationStartRequest,
  ): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(stableKey, '/calibrate/start'),
      opts ?? {},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async calibrateCapture(stableKey: string): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(stableKey, '/calibrate/capture'),
      {},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async calibrateSolve(stableKey: string): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(stableKey, '/calibrate/solve'),
      {},
      {timeoutMs: LONG_REQUEST_TIMEOUT_MS},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async calibrateCancel(stableKey: string): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      this.camPath(stableKey, '/calibrate/cancel'),
      {},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async deleteCalibrationSample(
    cameraKey: string,
    sampleId: number,
  ): Promise<DeleteCalibrationSampleResponse> {
    return this.requestJson<DeleteCalibrationSampleResponse>(
      'DELETE',
      this.camPath(
        cameraKey,
        `/calibrate/samples/${encodeURIComponent(String(sampleId))}`,
      ),
    );
  }

  async exportCalibrationJson(
    cameraKey: string,
    format: CalibrationIoFormat,
    width?: number,
    height?: number,
  ): Promise<Record<string, unknown>> {
    const params = new URLSearchParams({format});
    if (width !== undefined && Number.isFinite(width)) {
      params.set('width', String(Math.round(width)));
    }
    if (height !== undefined && Number.isFinite(height)) {
      params.set('height', String(Math.round(height)));
    }
    return this.requestJson<Record<string, unknown>>(
      'GET',
      this.camPath(cameraKey, `/calibrate/export?${params.toString()}`),
    );
  }

  async importCalibrationJson(
    cameraKey: string,
    format: CalibrationImportFormat,
    data: unknown,
  ): Promise<ImportCalibrationResponse> {
    return this.requestJson<ImportCalibrationResponse>(
      'POST',
      this.camPath(cameraKey, '/calibrate/import'),
      {format, data},
    );
  }

  async saveConfig(): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/config/save', {});
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async exportConfig(): Promise<Record<string, unknown>> {
    return this.requestJson<Record<string, unknown>>('GET', '/api/config/export');
  }

  async importConfig(config: Record<string, unknown>): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      '/api/config/import',
      config,
      {timeoutMs: LONG_REQUEST_TIMEOUT_MS},
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async setMatchLock(
    locked: boolean,
    opts?: {unlockToken?: string; confirm?: boolean},
  ): Promise<AppSnapshot> {
    const payload: {
      locked: boolean;
      unlock_token?: string;
      confirm?: boolean;
    } = {locked};
    if (opts?.unlockToken !== undefined) {
      payload.unlock_token = opts.unlockToken;
    }
    if (!locked && opts?.confirm !== undefined) {
      payload.confirm = opts.confirm;
    }
    const snap = await this.requestJson<AppSnapshot>(
      'POST',
      '/api/config/match-lock',
      payload,
    );
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async updateNt4(patch: Nt4ConfigPatch): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/nt4', patch);
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async updateTalos(patch: TalosConfigPatch): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/talos', patch);
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async updateFusion(patch: FusionConfigPatch): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/fusion', patch);
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async setFmsStreamPolicy(
    policy: FmsStreamPolicy,
  ): Promise<FmsStreamPolicyResponse> {
    const res = await this.requestJson<FmsStreamPolicyResponse>(
      'POST',
      '/api/fms/stream-policy',
      {fms_stream_policy: policy},
    );
    try {
      await this.refreshState();
    } catch {
      // Best-effort refresh so fms_stream_policy & fms_stream_mode_active update immediately.
    }
    return res;
  }

  async setFieldLayout(request: FieldLayoutRequest): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/layout', request);
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async triggerFaultScenario(
    scenario: FaultScenarioId,
    cameraKey?: string,
  ): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/sim/fault', {
      scenario,
      ...(cameraKey ? {camera_key: cameraKey} : {}),
    });
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async listRecordings(): Promise<RecordedEntry[]> {
    return this.requestJson<RecordedEntry[]>('GET', '/api/recordings');
  }

  async deleteRecording(filename: string): Promise<void> {
    await this.requestJson<unknown>(
      'DELETE',
      `/api/recordings/${encodeURIComponent(filename)}`,
    );
  }

  recordingDownloadUrl(imageUrlOrFilename: string): string {
    const trimmed = imageUrlOrFilename.trim();
    if (!trimmed) return '';
    if (/^(?:https?:|data:|blob:)/i.test(trimmed)) {
      return trimmed;
    }
    if (trimmed.startsWith('/')) {
      return `${this.httpBaseUrl}${trimmed}`;
    }
    return `${this.httpBaseUrl}/api/recordings/${encodeURIComponent(trimmed)}`;
  }

  async listMatches(): Promise<MatchListResponse> {
    const raw = await this.requestJson<unknown>('GET', '/api/matches');
    return normalizeMatchListResponse(raw);
  }

  async getMatch(matchId: string): Promise<MatchManifest> {
    const trimmed = matchId.trim();
    if (!trimmed) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, 'Match ID cannot be empty.', false);
    }
    const raw = await this.requestJson<unknown>(
      'GET',
      `/api/matches/${encodeURIComponent(trimmed)}`,
    );
    const manifest = normalizeMatchManifest(raw);
    if (!manifest) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed match manifest.',
        false,
      );
    }
    return manifest;
  }

  async getMatchTelemetry(matchId: string): Promise<MatchTelemetryResponse> {
    const trimmed = matchId.trim();
    if (!trimmed) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, 'Match ID cannot be empty.', false);
    }
    const raw = await this.requestJson<unknown>(
      'GET',
      `/api/matches/${encodeURIComponent(trimmed)}/telemetry`,
    );
    return normalizeMatchTelemetryResponse(raw, trimmed);
  }

  async getMatchOverlays(matchId: string): Promise<MatchOverlaysResponse> {
    const trimmed = matchId.trim();
    if (!trimmed) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, 'Match ID cannot be empty.', false);
    }
    const raw = await this.requestJson<unknown>(
      'GET',
      `/api/matches/${encodeURIComponent(trimmed)}/overlays`,
      undefined,
      {timeoutMs: LONG_REQUEST_TIMEOUT_MS},
    );
    return normalizeMatchOverlaysResponse(raw, trimmed);
  }

  private normalizeStartStopResponse(raw: unknown): MatchStartStopResponse {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed match recorder response.',
        false,
      );
    }
    const obj = raw as Record<string, unknown>;
    const match = obj.match !== undefined ? normalizeMatchManifest(obj.match) ?? undefined : undefined;
    const matchRecording =
      obj.match_recording !== undefined
        ? normalizeMatchRecordingStatus(obj.match_recording)
        : undefined;
    return {
      ok: Boolean(obj.ok),
      ...(match ? {match} : {}),
      ...(matchRecording ? {match_recording: matchRecording} : {}),
    };
  }

  async startMatchRecording(label?: string): Promise<MatchStartStopResponse> {
    const payload = label !== undefined && label.trim() ? {label: label.trim()} : {};
    const raw = await this.requestJson<unknown>('POST', '/api/matches/start', payload);
    return this.normalizeStartStopResponse(raw);
  }

  async stopMatchRecording(): Promise<MatchStartStopResponse> {
    const raw = await this.requestJson<unknown>(
      'POST',
      '/api/matches/stop',
      {},
      {timeoutMs: LONG_REQUEST_TIMEOUT_MS},
    );
    return this.normalizeStartStopResponse(raw);
  }

  async updateMatchRecordingConfig(
    patch: MatchRecordingConfigPatch,
  ): Promise<AppSnapshot> {
    const snap = await this.requestJson<AppSnapshot>('POST', '/api/matches/config', patch);
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async deleteMatch(matchId: string): Promise<MatchDeleteResponse> {
    const trimmed = matchId.trim();
    if (!trimmed) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, 'Match ID cannot be empty.', false);
    }
    const raw = await this.requestJson<unknown>(
      'DELETE',
      `/api/matches/${encodeURIComponent(trimmed)}`,
    );
    const obj =
      raw && typeof raw === 'object' && !Array.isArray(raw)
        ? (raw as Record<string, unknown>)
        : {};
    return {
      ok: obj.ok === undefined ? true : Boolean(obj.ok),
      deleted: typeof obj.deleted === 'string' ? obj.deleted : trimmed,
    };
  }

  getMatchVideoUrl(matchIdOrUrl: string, filename?: string): string {
    const trimmed = matchIdOrUrl.trim();
    if (!trimmed) return '';
    if (/^(?:https?:|data:|blob:)/i.test(trimmed)) {
      return trimmed;
    }
    if (trimmed.startsWith('/')) {
      return `${this.httpBaseUrl}${trimmed}`;
    }
    if (filename && filename.trim()) {
      return `${this.httpBaseUrl}/api/matches/${encodeURIComponent(trimmed)}/video/${encodeURIComponent(filename.trim())}`;
    }
    return `${this.httpBaseUrl}/api/matches/${encodeURIComponent(trimmed)}`;
  }

  async listModels(): Promise<MlCapabilities> {
    const raw = await this.requestJson<MlCapabilities>('GET', '/api/models');
    return (
      normalizeMlCapabilities(raw) ?? {
        models_dir: '',
        runtimes: [],
        compute_units: ['all', 'cpu_and_ne', 'cpu_and_gpu', 'cpu_only'],
        models: [],
      }
    );
  }

  async uploadModel(file: File): Promise<MlModelUploadResponse> {
    const filename = file.name?.trim() ?? '';
    if (!filename) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Model upload requires a non-empty filename.',
        false,
      );
    }
    if (file.size <= 0) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Model file is empty.',
        false,
      );
    }
    if (file.size > MAX_MODEL_UPLOAD_BYTES) {
      throw new TransportError(
        HTTP_STATUS_PAYLOAD_TOO_LARGE,
        `Model file exceeds maximum allowed upload size (${Math.round(MAX_MODEL_UPLOAD_BYTES / BYTES_PER_MIB)} MB).`,
        false,
      );
    }

    const url = `${this.httpBaseUrl}/api/models/upload?filename=${encodeURIComponent(filename)}`;
    const timeoutMs = MODEL_UPLOAD_TIMEOUT_MS;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && timeoutMs > 0
        ? globalThis.setTimeout(() => controller.abort(), timeoutMs)
        : null;

    let res: Response;
    try {
      res = await fetch(url, {
        method: 'POST',
        cache: 'no-store',
        headers: {'Content-Type': 'application/octet-stream'},
        body: file,
        ...(controller ? {signal: controller.signal} : {}),
      });
    } catch (err) {
      const isTimeout = err instanceof Error && err.name === 'AbortError';
      const msg = isTimeout
        ? `Model upload timed out after ${timeoutMs} ms`
        : err instanceof Error
          ? `Vision server unreachable: ${err.message}`
          : 'Vision server unreachable';
      throw new TransportError(0, msg, false);
    } finally {
      if (timeoutId !== null) {
        globalThis.clearTimeout(timeoutId);
      }
    }

    if (!res.ok) {
      throw await this.parseHttpError(res);
    }

    const text = await res.text();
    return JSON.parse(text) as MlModelUploadResponse;
  }

  async listFieldMeshes(): Promise<Field3dState> {
    const raw = await this.requestJson<unknown>('GET', '/api/field/meshes');
    return (
      normalizeField3dState(raw) ?? {
        fields_dir: '',
        active_mesh: '',
        metal_renderer_available: false,
        meshes: [],
      }
    );
  }

  async fetchActiveFieldMeshGlb(): Promise<ArrayBuffer | null> {
    const url = `${this.httpBaseUrl}/api/field/mesh.glb`;
    const timeoutMs = LONG_REQUEST_TIMEOUT_MS;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && timeoutMs > 0
        ? globalThis.setTimeout(() => controller.abort(), timeoutMs)
        : null;

    let res: Response;
    try {
      res = await fetch(url, {
        method: 'GET',
        cache: 'no-store',
        headers: {Accept: 'model/gltf-binary, application/octet-stream'},
        ...(controller ? {signal: controller.signal} : {}),
      });
    } catch (err) {
      const isTimeout = err instanceof Error && err.name === 'AbortError';
      const msg = isTimeout
        ? `Field mesh download timed out after ${timeoutMs} ms`
        : err instanceof Error
          ? `Vision server unreachable: ${err.message}`
          : 'Vision server unreachable';
      throw new TransportError(0, msg, false);
    } finally {
      if (timeoutId !== null) {
        globalThis.clearTimeout(timeoutId);
      }
    }

    if (res.status === HTTP_STATUS_NOT_FOUND) {
      return null;
    }
    if (!res.ok) {
      throw await this.parseHttpError(res);
    }
    return res.arrayBuffer();
  }

  async uploadFieldMesh(
    file: File,
    activate = true,
  ): Promise<FieldMeshUploadResponse> {
    const filename = file.name?.trim() ?? '';
    if (!filename || !filename.toLowerCase().endsWith('.glb')) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        '3D field upload requires a .glb (glTF 2.0 binary) file.',
        false,
      );
    }
    if (file.size <= 0) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        '3D field mesh file is empty.',
        false,
      );
    }
    if (file.size > MAX_FIELD_MESH_UPLOAD_BYTES) {
      throw new TransportError(
        HTTP_STATUS_PAYLOAD_TOO_LARGE,
        `3D field mesh exceeds maximum allowed upload size (${Math.round(MAX_FIELD_MESH_UPLOAD_BYTES / BYTES_PER_MIB)} MiB).`,
        false,
      );
    }

    const activateQuery = activate ? '&activate=1' : '';
    const url = `${this.httpBaseUrl}/api/field/mesh/upload?filename=${encodeURIComponent(filename)}${activateQuery}`;
    const timeoutMs = MODEL_UPLOAD_TIMEOUT_MS;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && timeoutMs > 0
        ? globalThis.setTimeout(() => controller.abort(), timeoutMs)
        : null;

    let res: Response;
    try {
      res = await fetch(url, {
        method: 'POST',
        cache: 'no-store',
        headers: {'Content-Type': 'application/octet-stream'},
        body: file,
        ...(controller ? {signal: controller.signal} : {}),
      });
    } catch (err) {
      const isTimeout = err instanceof Error && err.name === 'AbortError';
      const msg = isTimeout
        ? `3D field upload timed out after ${timeoutMs} ms`
        : err instanceof Error
          ? `Vision server unreachable: ${err.message}`
          : 'Vision server unreachable';
      throw new TransportError(0, msg, false);
    } finally {
      if (timeoutId !== null) {
        globalThis.clearTimeout(timeoutId);
      }
    }

    if (!res.ok) {
      throw await this.parseHttpError(res);
    }

    const text = await res.text();
    const parsed = JSON.parse(text) as FieldMeshUploadResponse;
    const normalizedField3d = normalizeField3dState(parsed.field_3d);
    if (!normalizedField3d) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed field_3d metadata after upload.',
        false,
      );
    }
    return {
      mesh: parsed.mesh,
      field_3d: normalizedField3d,
    };
  }

  async selectFieldMesh(mesh: string): Promise<Field3dState> {
    const raw = await this.requestJson<unknown>('POST', '/api/field/mesh/select', {
      mesh,
    });
    const normalized = normalizeField3dState(raw);
    if (!normalized) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed field_3d metadata after mesh selection.',
        false,
      );
    }
    return normalized;
  }

  async listAssetCatalog(): Promise<CatalogAssetStatus[]> {
    const raw = await this.requestJson<unknown>('GET', '/api/catalog');
    return normalizeAssetCatalog(raw) ?? [];
  }

  private normalizeCatalogDownloadResponse(raw: unknown): CatalogDownloadResponse {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed asset catalog download response.',
        false,
      );
    }
    const obj = raw as Record<string, unknown>;
    const assets = normalizeAssetCatalog(obj.assets);
    if (!assets) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed asset catalog list after download request.',
        false,
      );
    }
    const asset = normalizeCatalogAssetStatus(obj.asset) ?? undefined;
    return {
      accepted: Boolean(obj.accepted),
      ...(asset ? {asset} : {}),
      assets,
    };
  }

  async downloadCatalogAsset(id: string): Promise<CatalogDownloadResponse> {
    const trimmed = id.trim();
    if (!trimmed) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Catalog asset id cannot be empty.',
        false,
      );
    }
    const raw = await this.requestJson<unknown>('POST', '/api/catalog/download', {
      id: trimmed,
    });
    return this.normalizeCatalogDownloadResponse(raw);
  }

  async syncDefaultCatalogAssets(): Promise<CatalogDownloadResponse> {
    const raw = await this.requestJson<unknown>('POST', '/api/catalog/download', {
      sync_defaults: true,
    });
    return this.normalizeCatalogDownloadResponse(raw);
  }

  async fetchSlamGrid(): Promise<SlamGridData> {
    const raw = await this.requestJson<unknown>('GET', '/api/slam/grid');
    const normalized = normalizeSlamGridPayload(raw);
    if (!normalized) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed SLAM occupancy grid payload.',
        false,
      );
    }
    return normalized;
  }

  async fetchSlamCloud(): Promise<SlamCloudData> {
    const url = `${this.httpBaseUrl}/api/slam/cloud`;
    const timeoutMs = this.requestTimeoutMs;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && timeoutMs > 0
        ? globalThis.setTimeout(() => controller.abort(), timeoutMs)
        : null;

    let res: Response;
    try {
      res = await fetch(url, {
        method: 'GET',
        cache: 'no-store',
        headers: {Accept: 'application/octet-stream'},
        ...(controller ? {signal: controller.signal} : {}),
      });
    } catch (err) {
      const isTimeout = err instanceof Error && err.name === 'AbortError';
      const msg = isTimeout
        ? `SLAM cloud fetch timed out after ${timeoutMs} ms`
        : err instanceof Error
          ? `Vision server unreachable: ${err.message}`
          : 'Vision server unreachable';
      throw new TransportError(0, msg, false);
    } finally {
      if (timeoutId !== null) {
        globalThis.clearTimeout(timeoutId);
      }
    }

    if (!res.ok) {
      throw await this.parseHttpError(res);
    }
    const buf = await res.arrayBuffer();
    try {
      return parseSlamCloudBinary(buf);
    } catch (err) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        err instanceof Error ? err.message : 'Invalid SLM1 point cloud payload.',
        false,
      );
    }
  }

  async resetSlamMap(): Promise<SlamSummary> {
    const raw = await this.requestJson<unknown>('POST', '/api/slam/reset');
    const summary = normalizeSlamSummary(raw);
    if (!summary) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed SLAM summary after reset.',
        false,
      );
    }
    return summary;
  }

  async updateSlamConfig(patch: SlamMapConfigPatch): Promise<SlamSummary> {
    const raw = await this.requestJson<unknown>('POST', '/api/slam/config', patch);
    const summary = normalizeSlamSummary(raw);
    if (!summary) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Server returned malformed SLAM summary after config update.',
        false,
      );
    }
    return summary;
  }
}
