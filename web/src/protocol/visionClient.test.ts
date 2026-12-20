import {afterEach, describe, expect, it, vi} from 'vitest';
import {ReplayVisionTransport, sha256HexSync} from '../mock/replayTransport';
import {encodeSlamCloudBinary, encodeSlamGridCells} from './slamBinary';
import {LiveVisionTransport, TransportError} from './visionClient';

describe('LiveVisionTransport resilience', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('aborts hung fetches via AbortController timeout so pollInFlight never hangs', async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('Aborted');
          err.name = 'AbortError';
          reject(err);
        });
      });
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        requestTimeoutMs: 25,
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });
      await expect(transport.refreshState()).rejects.toThrow(/timed out/i);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('handles heartbeat WS frames and transitions silent open WS to reconnecting', () => {
    const changes: string[] = [];
    let activityCount = 0;

    class FakeWebSocket {
      static readonly OPEN = 1;
      readyState = FakeWebSocket.OPEN;
      binaryType = 'blob';
      onopen: (() => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      closed = false;
      send() {}
      close() {
        this.closed = true;
      }
    }

    const origWs = globalThis.WebSocket;
    let lastSock: FakeWebSocket | null = null;
    globalThis.WebSocket = class extends FakeWebSocket {
      constructor(_url: string) {
        super();
        lastSock = this;
      }
    } as unknown as typeof WebSocket;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 2000,
      });
      transport.start({
        onSnapshot() {},
        onPacket() {},
        onConnectionChange(st) {
          changes.push(st);
        },
        onLinkActivity() {
          activityCount += 1;
        },
      });

      expect(lastSock).not.toBeNull();
      lastSock!.onopen?.();
      expect(changes).toContain('connected');

      // Heartbeat frame keeps link alive and records activity
      const beforeHb = activityCount;
      lastSock!.onmessage?.({
        data: JSON.stringify({type: 'heartbeat', timestamp_ms: 12345}),
      } as MessageEvent);
      expect(activityCount).toBe(beforeHb + 1);

      // Before silence threshold -> still connected
      expect(transport.checkWsSilence(performance.now() + 500)).toBe(false);

      // Past 2000 ms silence -> closes socket and transitions to reconnecting
      expect(transport.checkWsSilence(performance.now() + 2500)).toBe(true);
      expect(lastSock!.closed).toBe(true);
      expect(changes[changes.length - 1]).toBe('reconnecting');

      transport.stop();
    } finally {
      globalThis.WebSocket = origWs;
    }
  });

  it('drives wsWatchTimer via real setInterval to detect WS silence without calling checkWsSilence directly', () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(50_000);
      const changes: string[] = [];

      class FakeWebSocket {
        static readonly OPEN = 1;
        readyState = FakeWebSocket.OPEN;
        binaryType = 'blob';
        onopen: (() => void) | null = null;
        onmessage: ((ev: MessageEvent) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        closed = false;
        send() {}
        close() {
          this.closed = true;
        }
      }

      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      let lastSock: FakeWebSocket | null = null;
      globalThis.WebSocket = class extends FakeWebSocket {
        constructor(_url: string) {
          super();
          lastSock = this;
        }
      } as unknown as typeof WebSocket;
      globalThis.fetch = vi.fn(() =>
        Promise.reject(new Error('skip poll')),
      ) as typeof fetch;

      try {
        const transport = new LiveVisionTransport({
          httpBaseUrl: 'http://127.0.0.1:5805',
          statePollMs: 0,
          wsSilenceTimeoutMs: 1200,
        });
        transport.start({
          onSnapshot() {},
          onPacket() {},
          onConnectionChange(st) {
            changes.push(st);
          },
        });

        lastSock!.onopen?.();
        expect(changes[changes.length - 1]).toBe('connected');

        // At +500 ms -> heartbeat refreshes WS activity
        vi.advanceTimersByTime(500);
        lastSock!.onmessage?.({
          data: JSON.stringify({type: 'heartbeat', timestamp_ms: 50500}),
        } as MessageEvent);

        // At +1500 ms (1000 ms since heartbeat < 1200 ms) -> still connected
        vi.advanceTimersByTime(1000);
        expect(lastSock!.closed).toBe(false);
        expect(changes[changes.length - 1]).toBe('connected');

        // At +2000 ms (1500 ms since heartbeat > 1200 ms) -> wsWatchTimer closes socket and marks reconnecting
        vi.advanceTimersByTime(500);
        expect(lastSock!.closed).toBe(true);
        expect(changes[changes.length - 1]).toBe('reconnecting');

        transport.stop();
      } finally {
        globalThis.WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    } finally {
      vi.useRealTimers();
    }
  });

  it('sends {locked} / unlock_token on setMatchLock (lock and unlock) and formats 403 remote errors clearly', async () => {
    const originalFetch = globalThis.fetch;
    const sentBodies: unknown[] = [];

    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      sentBodies.push(JSON.parse(String(init?.body ?? '{}')));
      if (sentBodies.length === 1) {
        return new Response(JSON.stringify({error: 'unlock_token_required'}), {
          status: 403,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (sentBodies.length === 2) {
        return new Response(JSON.stringify({error: 'invalid_unlock_token'}), {
          status: 403,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (sentBodies.length === 3) {
        return new Response(JSON.stringify({match_lock: true, cameras: []}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }
      return new Response(JSON.stringify({match_lock: false, cameras: []}), {
        status: 200,
        headers: {'Content-Type': 'application/json'},
      });
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      await expect(transport.setMatchLock(true)).rejects.toThrow(
        /Match Lock change rejected \(403\): remote Match Lock changes require a provisioned unlock token \(or use localhost\/SSH\)\./,
      );
      await expect(
        transport.setMatchLock(false, {unlockToken: 'wrong'}),
      ).rejects.toThrow(/403.*invalid unlock token/i);
      const lockSnap = await transport.setMatchLock(true, {
        unlockToken: 'right',
      });
      expect(lockSnap.match_lock).toBe(true);
      const unlockTokenSnap = await transport.setMatchLock(false, {
        unlockToken: 'right',
      });
      expect(unlockTokenSnap.match_lock).toBe(false);
      const loopbackSnap = await transport.setMatchLock(false);
      expect(loopbackSnap.match_lock).toBe(false);
      expect(sentBodies).toEqual([
        {locked: true},
        {locked: false, unlock_token: 'wrong'},
        {locked: true, unlock_token: 'right'},
        {locked: false, unlock_token: 'right'},
        {locked: false},
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('calls DELETE /calibrate/samples/<id> on deleteCalibrationSample and handles 423 Match Lock', async () => {
    const originalFetch = globalThis.fetch;
    const calls: Array<{url: string; method: string}> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({url: String(input), method: init?.method ?? 'GET'});
      if (calls.length === 1) {
        return new Response(
          JSON.stringify({
            ok: true,
            calibration: {
              active: true,
              resolution_key: '1280x720',
              samples_captured: 1,
              min_samples: 12,
              coverage_grid: [1, 0, 0, 0, 0, 0, 0, 0, 0],
              scale_buckets: {near: 1, mid: 0, far: 0},
              skew_diversity_ok: false,
              ready_to_solve: false,
              guidance: 'Move board',
              last_reproj_error_px: null,
              last_quality_label: null,
              error: null,
              samples: [
                {
                  id: 2,
                  cell_row: 0,
                  cell_col: 0,
                  scale_bucket: 'near',
                  skewed: true,
                  reproj_error_px: -1,
                },
              ],
            },
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response(
        JSON.stringify({error: 'match_lock_active', match_lock: true}),
        {status: 423, headers: {'Content-Type': 'application/json'}},
      );
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const res = await transport.deleteCalibrationSample('usb/port1', 7);
      expect(res.ok).toBe(true);
      expect(res.calibration.samples_captured).toBe(1);
      expect(res.calibration.samples).toHaveLength(1);
      expect(res.calibration.samples?.[0].id).toBe(2);

      await expect(
        transport.deleteCalibrationSample('usb/port1', 2),
      ).rejects.toMatchObject({
        name: 'TransportError',
        status: 423,
        locked: true,
      } satisfies Partial<TransportError>);

      expect(calls).toEqual([
        {
          url: 'http://127.0.0.1:5805/api/cameras/usb%2Fport1/calibrate/samples/7',
          method: 'DELETE',
        },
        {
          url: 'http://127.0.0.1:5805/api/cameras/usb%2Fport1/calibrate/samples/2',
          method: 'DELETE',
        },
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('queries GET /calibrate/export with format and optional width/height in exportCalibrationJson', async () => {
    const originalFetch = globalThis.fetch;
    const urls: string[] = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(init?.method).toBe('GET');
      urls.push(String(input));
      if (urls.length === 1) {
        return new Response(
          JSON.stringify({image_width: 1280, image_height: 720, distortion_model: 'brown_conrady'}),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response(
        JSON.stringify({resolution: {width: 640, height: 480}, lensModel: 'LENSMODEL_OPENCV'}),
        {status: 200, headers: {'Content-Type': 'application/json'}},
      );
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const opencvDoc = await transport.exportCalibrationJson('cam-front', 'opencv');
      expect(opencvDoc.image_width).toBe(1280);

      const pvDoc = await transport.exportCalibrationJson('cam-front', 'photonvision', 640, 480);
      expect(pvDoc.lensModel).toBe('LENSMODEL_OPENCV');

      expect(urls).toEqual([
        'http://127.0.0.1:5805/api/cameras/cam-front/calibrate/export?format=opencv',
        'http://127.0.0.1:5805/api/cameras/cam-front/calibrate/export?format=photonvision&width=640&height=480',
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('posts {format, data} to /calibrate/import in importCalibrationJson', async () => {
    const originalFetch = globalThis.fetch;
    const requests: Array<{url: string; method: string; body: unknown}> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      requests.push({
        url: String(input),
        method: init?.method ?? 'GET',
        body: JSON.parse(String(init?.body ?? '{}')),
      });
      return new Response(
        JSON.stringify({
          ok: true,
          resolution: '1280x720',
          calibration_record: {
            width: 1280,
            height: 720,
            distortion_model: 'brown_conrady',
            fx: 820,
            fy: 820,
            cx: 640,
            cy: 360,
            reproj_error_px: 0.25,
            held_out_reproj_error_px: -1,
            max_corner_uncertainty_px: 0,
            quality_label: 'Good',
            timestamp_iso: '2026-04-01T00:00:00Z',
          },
        }),
        {status: 200, headers: {'Content-Type': 'application/json'}},
      );
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const payload = {image_width: 1280, image_height: 720};
      for (const fmt of ['auto', 'opencv', 'photonvision'] as const) {
        const res = await transport.importCalibrationJson('cam-0', fmt, payload);
        expect(res.ok).toBe(true);
        expect(res.resolution).toBe('1280x720');
        expect(res.calibration_record.fx).toBe(820);
      }
      expect(requests).toEqual([
        {
          url: 'http://127.0.0.1:5805/api/cameras/cam-0/calibrate/import',
          method: 'POST',
          body: {format: 'auto', data: payload},
        },
        {
          url: 'http://127.0.0.1:5805/api/cameras/cam-0/calibrate/import',
          method: 'POST',
          body: {format: 'opencv', data: payload},
        },
        {
          url: 'http://127.0.0.1:5805/api/cameras/cam-0/calibrate/import',
          method: 'POST',
          body: {format: 'photonvision', data: payload},
        },
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('computes RFC 6234 SHA-256 hashes and marks imported calibrations without RMSE as Unknown', async () => {
    expect(sha256HexSync('')).toBe(
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );
    expect(sha256HexSync('abc')).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );
    expect(
      sha256HexSync('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'),
    ).toBe('248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');

    const replay = new ReplayVisionTransport();
    const snap = await replay.refreshState();
    const camKey = snap.cameras[0].stable_key;
    const res = await replay.importCalibrationJson(camKey, 'opencv', {
      image_width: 1280,
      image_height: 720,
      camera_matrix: {rows: 3, cols: 3, data: [812, 0, 640, 0, 814, 360, 0, 0, 1]},
      dist_coeffs: {rows: 1, cols: 5, data: [0, 0, 0, 0, 0]},
    });
    expect(res.ok).toBe(true);
    expect(res.calibration_record.quality_label).toBe('Unknown');
    expect(res.calibration_record.reproj_error_px).toBe(-1);
    expect(res.calibration_record.imported).toBe(true);
  });

  it('resolves relative recording image_url paths against httpBaseUrl without double-prefixing', () => {
    const transport = new LiveVisionTransport({
      httpBaseUrl: 'http://10.56.87.11:5805/',
      statePollMs: 0,
      wsSilenceTimeoutMs: 0,
    });
    expect(transport.recordingDownloadUrl('/api/recordings/0001_cam0.bmp')).toBe(
      'http://10.56.87.11:5805/api/recordings/0001_cam0.bmp',
    );
    expect(transport.recordingDownloadUrl('0001_cam0.bmp')).toBe(
      'http://10.56.87.11:5805/api/recordings/0001_cam0.bmp',
    );
    expect(transport.recordingDownloadUrl('https://cdn.local/snap.png')).toBe(
      'https://cdn.local/snap.png',
    );
    expect(transport.getServerHost()).toBe('10.56.87.11:5805');
  });

  it('pauses periodic GET /api/state polling while WebSocket is OPEN and active, and resumes when WS closes', async () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(100_000);
      let stateFetchCount = 0;

      class FakeWebSocket {
        static readonly CONNECTING = 0;
        static readonly OPEN = 1;
        static readonly CLOSED = 3;
        readyState = FakeWebSocket.CONNECTING;
        binaryType = 'blob';
        onopen: (() => void) | null = null;
        onmessage: ((ev: MessageEvent) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        send() {}
        close() {
          this.readyState = FakeWebSocket.CLOSED;
        }
      }

      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      let lastSock: FakeWebSocket | null = null;
      globalThis.WebSocket = class extends FakeWebSocket {
        constructor(_url: string) {
          super();
          lastSock = this;
        }
      } as unknown as typeof WebSocket;
      globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).endsWith('/api/state')) {
          stateFetchCount += 1;
        }
        return new Response(JSON.stringify({cameras: []}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }) as typeof fetch;

      try {
        const transport = new LiveVisionTransport({
          httpBaseUrl: 'http://127.0.0.1:5805',
          statePollMs: 1000,
          wsSilenceTimeoutMs: 0,
        });
        transport.start({
          onSnapshot() {},
          onPacket() {},
          onConnectionChange() {},
        });

        // Flush initial pollStateQuietly() so pollInFlight resets to false
        await Promise.resolve();
        await Promise.resolve();
        lastSock!.readyState = FakeWebSocket.OPEN;
        lastSock!.onopen?.();
        await Promise.resolve();
        await Promise.resolve();
        const countAfterOpen = stateFetchCount;
        expect(countAfterOpen).toBeGreaterThanOrEqual(1);

        // Keep WS active with periodic heartbeats over 3 poll cycles -> zero extra /api/state fetches
        for (let i = 0; i < 3; i++) {
          await vi.advanceTimersByTimeAsync(1000);
          lastSock!.onmessage?.({
            data: JSON.stringify({type: 'heartbeat', timestamp_ms: 100_000 + i * 1000}),
          } as MessageEvent);
        }
        expect(stateFetchCount).toBe(countAfterOpen);

        // Close WS (next reconnect socket stays CONNECTING) -> fallback periodic polling resumes
        lastSock!.readyState = FakeWebSocket.CLOSED;
        lastSock!.onclose?.();
        await vi.advanceTimersByTimeAsync(1000);
        expect(stateFetchCount).toBeGreaterThan(countAfterOpen);

        transport.stop();
      } finally {
        globalThis.WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    } finally {
      vi.useRealTimers();
    }
  });

  it('uses extended 30 s per-request timeout for calibrateSolve, importConfig, and rescanCameras', async () => {
    vi.useFakeTimers();
    const originalFetch = globalThis.fetch;
    globalThis.fetch = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
      return new Promise<Response>((resolve, reject) => {
        const timer = globalThis.setTimeout(() => {
          resolve(
            new Response(JSON.stringify({cameras: []}), {
              status: 200,
              headers: {'Content-Type': 'application/json'},
            }),
          );
        }, 100);
        init?.signal?.addEventListener('abort', () => {
          globalThis.clearTimeout(timer);
          const err = new Error('Aborted');
          err.name = 'AbortError';
          reject(err);
        });
      });
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        requestTimeoutMs: 25,
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      // Normal request aborts at 25 ms
      const fastFail = transport.refreshState();
      const fastExpect = expect(fastFail).rejects.toThrow(/timed out after 25 ms/i);
      await vi.advanceTimersByTimeAsync(30);
      await fastExpect;

      // Heavy requests survive 100 ms under the 30_000 ms per-request timeout
      const solvePromise = transport.calibrateSolve('cam-0');
      await vi.advanceTimersByTimeAsync(110);
      await expect(solvePromise).resolves.toMatchObject({cameras: []});

      const rescanPromise = transport.rescanCameras();
      await vi.advanceTimersByTimeAsync(110);
      await expect(rescanPromise).resolves.toMatchObject({cameras: []});

      const importPromise = transport.importConfig({});
      await vi.advanceTimersByTimeAsync(110);
      await expect(importPromise).resolves.toMatchObject({cameras: []});
    } finally {
      globalThis.fetch = originalFetch;
      vi.useRealTimers();
    }
  });

  it('fetches GET /api/models and uploads raw binary to POST /api/models/upload?filename= with Match Lock handling', async () => {
    const originalFetch = globalThis.fetch;
    const calls: Array<{url: string; method: string; contentType: string | null}> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      calls.push({
        url: String(input),
        method: init?.method ?? 'GET',
        contentType: headers.get('Content-Type'),
      });
      if (calls.length === 1) {
        return new Response(
          JSON.stringify({
            models_dir: '/Users/frc/.config/frc-vision/models',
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
            models: [],
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (calls.length === 2) {
        return new Response(
          JSON.stringify({
            model: {
              name: 'my_model.mlmodel',
              path: 'my_model.mlmodel',
              runtime: 'coreml',
              format: '.mlmodel',
              size_bytes: 5,
              modified_iso: '2026-04-01T00:00:00Z',
            },
            models: [
              {
                name: 'my_model.mlmodel',
                path: 'my_model.mlmodel',
                runtime: 'coreml',
                format: '.mlmodel',
                size_bytes: 5,
                modified_iso: '2026-04-01T00:00:00Z',
              },
            ],
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response(
        JSON.stringify({error: 'match_lock_active', match_lock: true}),
        {status: 423, headers: {'Content-Type': 'application/json'}},
      );
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const caps = await transport.listModels();
      expect(caps.models_dir).toBe('/Users/frc/.config/frc-vision/models');
      expect(caps.runtimes[0].runtime).toBe('coreml');

      const file = new File([new Uint8Array([1, 2, 3, 4, 5])], 'my_model.mlmodel', {
        type: 'application/octet-stream',
      });
      const uploaded = await transport.uploadModel(file);
      expect(uploaded.model.name).toBe('my_model.mlmodel');
      expect(uploaded.models).toHaveLength(1);

      // Empty file fails closed before fetch
      const emptyFile = new File([], 'empty.mlmodel');
      await expect(transport.uploadModel(emptyFile)).rejects.toMatchObject({
        status: 400,
      });

      // Match Lock 423 propagates cleanly
      await expect(transport.uploadModel(file)).rejects.toMatchObject({
        status: 423,
        locked: true,
      });

      expect(calls).toEqual([
        {
          url: 'http://127.0.0.1:5805/api/models',
          method: 'GET',
          contentType: null,
        },
        {
          url: 'http://127.0.0.1:5805/api/models/upload?filename=my_model.mlmodel',
          method: 'POST',
          contentType: 'application/octet-stream',
        },
        {
          url: 'http://127.0.0.1:5805/api/models/upload?filename=my_model.mlmodel',
          method: 'POST',
          contentType: 'application/octet-stream',
        },
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('fetches /api/slam/grid, /api/slam/cloud (SLM1 binary), /api/slam/reset, and /api/slam/config fail-closed', async () => {
    const originalFetch = globalThis.fetch;
    const cells = new Uint8Array([0, 30, 220, 255]);
    const cloudBuf = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 9,
      voxel_size_m: 0.08,
      min_z_m: 0.1,
      max_z_m: 1.8,
      points: [{x_m: 2.0, y_m: -1.0, z_m: 0.9, r: 200, g: 100, b: 50, confidence: 240}],
    });
    const calls: string[] = [];

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      const method = init?.method ?? 'GET';
      calls.push(`${method} ${url}`);
      if (url.endsWith('/api/slam/grid')) {
        return new Response(
          JSON.stringify({
            version: 9,
            active: true,
            frame_mode: 'field',
            scale_method: 'apriltag',
            scale_confidence: 0.94,
            scale_factor: 1.0,
            scale_shift: 0.0,
            origin_x_m: -8.27,
            origin_y_m: -4.03,
            resolution_m: 0.1,
            width: 2,
            height: 2,
            occupied_cells: 2,
            voxel_count: 1,
            integrated_frames: 12,
            trail: [[0, 0, 0]],
            cells_b64: encodeSlamGridCells(cells),
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (url.endsWith('/api/slam/cloud')) {
        return new Response(cloudBuf, {
          status: 200,
          headers: {'Content-Type': 'application/octet-stream'},
        });
      }
      if (url.endsWith('/api/slam/reset') || url.endsWith('/api/slam/config')) {
        return new Response(
          JSON.stringify({
            active: true,
            has_depth_pipeline: true,
            enabled_depth_cameras: ['cam-front'],
            frame_mode: 'field',
            scale_method: 'apriltag',
            scale_confidence: 0.9,
            scale_factor: 1.0,
            scale_shift: 0.0,
            integrated_frames: 0,
            voxel_count: 0,
            occupied_cells: 0,
            version: 10,
            last_update_ns: 0,
            config: {voxel_size_m: 0.12},
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response('not found', {status: 404});
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const grid = await transport.fetchSlamGrid();
      expect(grid.version).toBe(9);
      expect(Array.from(grid.cells)).toEqual([0, 30, 220, 255]);

      const cloud = await transport.fetchSlamCloud();
      expect(cloud.version).toBe(9);
      expect(cloud.point_count).toBe(1);

      const resetRes = await transport.resetSlamMap();
      expect(resetRes.voxel_count).toBe(0);

      const cfgRes = await transport.updateSlamConfig({voxel_size_m: 0.12});
      expect(cfgRes.config.voxel_size_m).toBeCloseTo(0.12, 5);

      expect(calls).toEqual([
        'GET http://127.0.0.1:5805/api/slam/grid',
        'GET http://127.0.0.1:5805/api/slam/cloud',
        'POST http://127.0.0.1:5805/api/slam/reset',
        'POST http://127.0.0.1:5805/api/slam/config',
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('fetches /api/field/meshes, /api/field/mesh.glb (200 & 404 procedural), /api/field/mesh/upload, and /api/field/mesh/select', async () => {
    const originalFetch = globalThis.fetch;
    const fakeGlb = new Uint8Array([0x67, 0x6c, 0x54, 0x46, 2, 0, 0, 0, 12, 0, 0, 0]);
    let meshGetCount = 0;
    const calls: string[] = [];

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      const method = init?.method ?? 'GET';
      calls.push(`${method} ${url}`);

      if (url.endsWith('/api/field/meshes')) {
        return new Response(
          JSON.stringify({
            fields_dir: '/Users/frc/.config/frc-vision/fields',
            active_mesh: 'rebuilt.glb',
            metal_renderer_available: true,
            meshes: [
              {
                name: 'rebuilt.glb',
                path: 'rebuilt.glb',
                size_bytes: 12,
                modified_iso: '2026-04-15T00:00:00Z',
              },
            ],
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (url.endsWith('/api/field/mesh.glb')) {
        meshGetCount += 1;
        if (meshGetCount === 1) {
          return new Response(fakeGlb, {
            status: 200,
            headers: {'Content-Type': 'model/gltf-binary'},
          });
        }
        return new Response(JSON.stringify({error: 'procedural'}), {status: 404});
      }
      if (url.includes('/api/field/mesh/upload')) {
        return new Response(
          JSON.stringify({
            mesh: {
              name: 'arena.glb',
              path: 'arena.glb',
              size_bytes: 12,
              modified_iso: '2026-04-15T00:00:00Z',
            },
            field_3d: {
              fields_dir: '/Users/frc/.config/frc-vision/fields',
              active_mesh: 'arena.glb',
              metal_renderer_available: true,
              meshes: [
                {
                  name: 'arena.glb',
                  path: 'arena.glb',
                  size_bytes: 12,
                  modified_iso: '2026-04-15T00:00:00Z',
                },
              ],
            },
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (url.endsWith('/api/field/mesh/select')) {
        return new Response(
          JSON.stringify({
            fields_dir: '/Users/frc/.config/frc-vision/fields',
            active_mesh: '',
            metal_renderer_available: true,
            meshes: [],
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response('not found', {status: 404});
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const list = await transport.listFieldMeshes();
      expect(list.active_mesh).toBe('rebuilt.glb');
      expect(list.metal_renderer_available).toBe(true);

      const glb200 = await transport.fetchActiveFieldMeshGlb();
      expect(glb200?.byteLength).toBe(12);
      const glb404 = await transport.fetchActiveFieldMeshGlb();
      expect(glb404).toBeNull();

      // Rejects non-.glb fail-closed before fetch
      await expect(
        transport.uploadFieldMesh(new File([fakeGlb], 'bad.obj')),
      ).rejects.toMatchObject({status: 400});

      const uploaded = await transport.uploadFieldMesh(
        new File([fakeGlb], 'arena.glb'),
        true,
      );
      expect(uploaded.mesh.name).toBe('arena.glb');
      expect(uploaded.field_3d.active_mesh).toBe('arena.glb');

      const selected = await transport.selectFieldMesh('');
      expect(selected.active_mesh).toBe('');

      expect(calls).toEqual([
        'GET http://127.0.0.1:5805/api/field/meshes',
        'GET http://127.0.0.1:5805/api/field/mesh.glb',
        'GET http://127.0.0.1:5805/api/field/mesh.glb',
        'POST http://127.0.0.1:5805/api/field/mesh/upload?filename=arena.glb&activate=1',
        'POST http://127.0.0.1:5805/api/field/mesh/select',
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('fetches GET /api/catalog and posts POST /api/catalog/download for single asset and sync_defaults (and propagates 423 Match Lock)', async () => {
    const originalFetch = globalThis.fetch;
    const calls: Array<{method: string; url: string; body: string}> = [];
    let locked = false;

    const sampleAsset = {
      id: 'depth_p6',
      name: 'DepthAnythingV2SmallF16P6.mlpackage',
      display_name: 'DepthAnything v2 Small (FP16-P6)',
      description: 'CoreML depth',
      kind: 'ml_depth',
      runtime: 'coreml',
      target_dir: 'models',
      default_sync: true,
      size_bytes: 19_000_000,
      installed: false,
      state: 'not_installed',
      progress_pct: 0,
      error: '',
    };

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      const method = init?.method ?? 'GET';
      const body = typeof init?.body === 'string' ? init.body : '';
      calls.push({method, url, body});

      if (url.endsWith('/api/catalog') && method === 'GET') {
        return new Response(JSON.stringify({assets: [sampleAsset]}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (url.endsWith('/api/catalog/download') && method === 'POST') {
        if (locked) {
          return new Response(JSON.stringify({error: 'Match Lock active', locked: true}), {
            status: 423,
            headers: {'Content-Type': 'application/json'},
          });
        }
        const downloading = {...sampleAsset, state: 'downloading', progress_pct: 25};
        return new Response(
          JSON.stringify({accepted: true, asset: downloading, assets: [downloading]}),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response('not found', {status: 404});
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const list = await transport.listAssetCatalog();
      expect(list).toHaveLength(1);
      expect(list[0].id).toBe('depth_p6');

      await expect(transport.downloadCatalogAsset('  ')).rejects.toMatchObject({status: 400});

      const dl = await transport.downloadCatalogAsset('depth_p6');
      expect(dl.accepted).toBe(true);
      expect(dl.asset?.state).toBe('downloading');
      expect(dl.asset?.progress_pct).toBe(25);

      const sync = await transport.syncDefaultCatalogAssets();
      expect(sync.accepted).toBe(true);
      expect(sync.assets).toHaveLength(1);

      locked = true;
      await expect(transport.downloadCatalogAsset('depth_p6')).rejects.toMatchObject({
        status: 423,
        locked: true,
      });

      expect(calls).toEqual([
        {method: 'GET', url: 'http://127.0.0.1:5805/api/catalog', body: ''},
        {
          method: 'POST',
          url: 'http://127.0.0.1:5805/api/catalog/download',
          body: JSON.stringify({id: 'depth_p6'}),
        },
        {
          method: 'POST',
          url: 'http://127.0.0.1:5805/api/catalog/download',
          body: JSON.stringify({sync_defaults: true}),
        },
        {
          method: 'POST',
          url: 'http://127.0.0.1:5805/api/catalog/download',
          body: JSON.stringify({id: 'depth_p6'}),
        },
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('surfaces initial GET /api/state HTTP 403 forbidden Host header via onError while keeping post-connect reboot polls quiet', async () => {
    const origFetch = globalThis.fetch;
    const origWs = globalThis.WebSocket;
    let mode: 'forbidden' | 'ok' | 'network_down' = 'forbidden';

    class StubWebSocket {
      static readonly OPEN = 1;
      static readonly CLOSED = 3;
      readyState = StubWebSocket.CLOSED;
      binaryType = 'blob';
      onopen: (() => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      send() {}
      close() {}
    }

    globalThis.WebSocket = StubWebSocket as unknown as typeof WebSocket;
    globalThis.fetch = vi.fn(async () => {
      if (mode === 'forbidden') {
        return new Response(JSON.stringify({error: 'forbidden Host header'}), {
          status: 403,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (mode === 'ok') {
        return new Response(JSON.stringify({cameras: []}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }
      throw new TypeError('Failed to fetch');
    }) as typeof fetch;

    try {
      const reportedErrors: Error[] = [];
      let snapshots = 0;
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://outlierss-mac-mini.local:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });
      transport.start({
        onSnapshot() {
          snapshots += 1;
        },
        onPacket() {},
        onConnectionChange() {},
        onError(err) {
          reportedErrors.push(err);
        },
      });

      // Flush initial pollStateQuietly() microtasks -> 403 surfaces immediately via onError
      await new Promise((r) => setTimeout(r, 0));
      expect(snapshots).toBe(0);
      expect(reportedErrors).toHaveLength(1);
      const firstErr = reportedErrors[0] as TransportError;
      expect(firstErr).toBeInstanceOf(TransportError);
      expect(firstErr.status).toBe(403);
      expect(firstErr.code).toBe('forbidden Host header');
      expect(firstErr.message).toMatch(/403.*forbidden Host header/i);

      // Once a snapshot arrives via refreshState, transient network-down background polls stay quiet
      mode = 'ok';
      await transport.refreshState();
      expect(snapshots).toBe(1);

      mode = 'network_down';
      await (transport as unknown as {pollStateQuietly(): Promise<void>}).pollStateQuietly();
      expect(reportedErrors).toHaveLength(1);

      transport.stop();
    } finally {
      globalThis.fetch = origFetch;
      globalThis.WebSocket = origWs;
    }
  });

  it('calls DELETE /api/cameras/offline on clearOfflineCameras and propagates 423 Match Lock', async () => {
    const origFetch = globalThis.fetch;
    const calls: Array<{method: string; url: string}> = [];
    let locked = false;

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({method: init?.method ?? 'GET', url: String(input)});
      if (locked) {
        return new Response(
          JSON.stringify({error: 'Match Lock active', match_lock: true}),
          {status: 423, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response(JSON.stringify({cameras: [], match_lock: false}), {
        status: 200,
        headers: {'Content-Type': 'application/json'},
      });
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });
      const res = await transport.clearOfflineCameras();
      expect(res.cameras).toEqual([]);

      locked = true;
      await expect(transport.clearOfflineCameras()).rejects.toMatchObject({
        name: 'TransportError',
        status: 423,
        locked: true,
      });

      expect(calls).toEqual([
        {method: 'DELETE', url: 'http://127.0.0.1:5805/api/cameras/offline'},
        {method: 'DELETE', url: 'http://127.0.0.1:5805/api/cameras/offline'},
      ]);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('calls quarantine/clear and latency-calibration/{start,finish,cancel}, parsing 422 cleanly while propagating 423 Match Lock', async () => {
    const origFetch = globalThis.fetch;
    const calls: Array<{method: string; url: string; body: string}> = [];
    let finishMode: 'ok' | 'unprocessable' | 'locked' = 'ok';

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      const body = typeof init?.body === 'string' ? init.body : '';
      calls.push({method, url, body});

      if (url.endsWith('/api/state')) {
        return new Response(JSON.stringify({cameras: [], match_lock: false}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (url.endsWith('/quarantine/clear')) {
        return new Response(
          JSON.stringify({ok: true, stable_key: 'cam/1', quarantined: false}),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (url.endsWith('/latency-calibration/start')) {
        return new Response(
          JSON.stringify({ok: true, stable_key: 'cam/1', active: true, sample_count: 0}),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (url.endsWith('/latency-calibration/finish')) {
        if (finishMode === 'locked') {
          return new Response(
            JSON.stringify({error: 'Match Lock active', match_lock: true}),
            {status: 423, headers: {'Content-Type': 'application/json'}},
          );
        }
        if (finishMode === 'unprocessable') {
          return new Response(
            JSON.stringify({
              ok: false,
              error: 'Peak spin rate 12 deg/s below 30 deg/s minimum',
              sample_count: 25,
              peak_omega_deg_s: 12.0,
              r_squared: 0.31,
            }),
            {status: 422, headers: {'Content-Type': 'application/json'}},
          );
        }
        return new Response(
          JSON.stringify({
            ok: true,
            stable_key: 'cam/1',
            solved_latency_offset_ms: 28.5,
            delta_latency_ms: 28.5,
            r_squared: 0.94,
            peak_omega_deg_s: 76.2,
            sample_count: 48,
            applied: true,
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      if (url.endsWith('/latency-calibration/cancel')) {
        return new Response(
          JSON.stringify({ok: true, stable_key: 'cam/1', active: false}),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response('{}', {status: 404});
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const q = await transport.clearCameraQuarantine('cam/1');
      expect(q).toEqual({ok: true, stable_key: 'cam/1', quarantined: false});

      const started = await transport.startLatencyCalibration('cam/1');
      expect(started.active).toBe(true);

      const solved = await transport.finishLatencyCalibration('cam/1', true);
      expect(solved.ok).toBe(true);
      expect(solved.solved_latency_offset_ms).toBeCloseTo(28.5);
      expect(solved.applied).toBe(true);

      // 422 returns structured failure object cleanly without throwing
      finishMode = 'unprocessable';
      const rejected = await transport.finishLatencyCalibration('cam/1', false);
      expect(rejected.ok).toBe(false);
      expect(rejected.error).toContain('30 deg/s');
      expect(rejected.peak_omega_deg_s).toBeCloseTo(12.0);
      expect(rejected.r_squared).toBeCloseTo(0.31);

      // 423 Match Lock still throws TransportError
      finishMode = 'locked';
      await expect(
        transport.finishLatencyCalibration('cam/1', true),
      ).rejects.toMatchObject({name: 'TransportError', status: 423, locked: true});

      const cancelled = await transport.cancelLatencyCalibration('cam/1');
      expect(cancelled.active).toBe(false);

      const apiUrls = calls
        .filter((c) => !c.url.endsWith('/api/state'))
        .map((c) => `${c.method} ${c.url} ${c.body}`);
      expect(apiUrls).toEqual([
        'POST http://127.0.0.1:5805/api/cameras/cam%2F1/quarantine/clear {}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2F1/latency-calibration/start {}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2F1/latency-calibration/finish {"apply":true}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2F1/latency-calibration/finish {"apply":false}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2F1/latency-calibration/finish {"apply":true}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2F1/latency-calibration/cancel {}',
      ]);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('posts POST /api/fms/stream-policy and propagates 423 Match Lock and 400 validation errors', async () => {
    const origFetch = globalThis.fetch;
    const calls: Array<{method: string; url: string; body: string}> = [];
    let mode: 'ok' | 'locked' | 'invalid' = 'ok';

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      const method = init?.method ?? 'GET';
      const body = typeof init?.body === 'string' ? init.body : '';
      calls.push({method, url, body});
      if (url.endsWith('/api/state')) {
        return new Response(JSON.stringify({version: 'test', cameras: []}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (url.endsWith('/api/fms/stream-policy')) {
        if (mode === 'locked') {
          return new Response(JSON.stringify({error: 'Match Lock active', locked: true}), {
            status: 423,
            headers: {'Content-Type': 'application/json'},
          });
        }
        if (mode === 'invalid') {
          return new Response(JSON.stringify({error: 'Invalid fms_stream_policy'}), {
            status: 400,
            headers: {'Content-Type': 'application/json'},
          });
        }
        const parsed = JSON.parse(body) as {fms_stream_policy: string};
        return new Response(
          JSON.stringify({
            ok: true,
            fms_stream_policy: parsed.fms_stream_policy,
            fms_stream_mode_active: parsed.fms_stream_policy === 'shed' ? 'shed' : 'none',
            stream_shed_for_fms: parsed.fms_stream_policy === 'shed',
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response('{}', {status: 404});
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const res = await transport.setFmsStreamPolicy('shed');
      expect(res).toEqual({
        ok: true,
        fms_stream_policy: 'shed',
        fms_stream_mode_active: 'shed',
        stream_shed_for_fms: true,
      });

      mode = 'locked';
      await expect(transport.setFmsStreamPolicy('normal')).rejects.toMatchObject({
        name: 'TransportError',
        status: 423,
        locked: true,
      });

      mode = 'invalid';
      await expect(
        transport.setFmsStreamPolicy('normal'),
      ).rejects.toMatchObject({name: 'TransportError', status: 400});

      const policyCalls = calls
        .filter((c) => c.url.endsWith('/api/fms/stream-policy'))
        .map((c) => `${c.method} ${c.url} ${c.body}`);
      expect(policyCalls).toEqual([
        'POST http://127.0.0.1:5805/api/fms/stream-policy {"fms_stream_policy":"shed"}',
        'POST http://127.0.0.1:5805/api/fms/stream-policy {"fms_stream_policy":"normal"}',
        'POST http://127.0.0.1:5805/api/fms/stream-policy {"fms_stream_policy":"normal"}',
      ]);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('posts POST /api/cameras/<key>/rebind for move & swap and propagates 423 Match Lock and 400/404 errors', async () => {
    const origFetch = globalThis.fetch;
    const calls: Array<{method: string; url: string; body: string}> = [];
    let mode: 'moved' | 'swapped' | 'locked' | 'bad_request' | 'not_found' = 'moved';

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      const method = init?.method ?? 'GET';
      const body = typeof init?.body === 'string' ? init.body : '';
      calls.push({method, url, body});
      if (url.endsWith('/api/state')) {
        return new Response(JSON.stringify({version: 'test', cameras: []}), {
          status: 200,
          headers: {'Content-Type': 'application/json'},
        });
      }
      if (url.includes('/rebind')) {
        if (mode === 'locked') {
          return new Response(JSON.stringify({error: 'Match Lock active', locked: true}), {
            status: 423,
            headers: {'Content-Type': 'application/json'},
          });
        }
        if (mode === 'bad_request') {
          return new Response(JSON.stringify({error: 'Target must be live'}), {
            status: 400,
            headers: {'Content-Type': 'application/json'},
          });
        }
        if (mode === 'not_found') {
          return new Response(JSON.stringify({error: 'Unknown camera'}), {
            status: 404,
            headers: {'Content-Type': 'application/json'},
          });
        }
        if (mode === 'swapped') {
          return new Response(
            JSON.stringify({
              ok: true,
              action: 'swapped',
              source_stable_key: 'cam/a',
              target_stable_key: 'cam/b',
              source_camera_name: 'Front_Right',
              target_camera_name: 'Front_Left',
              calibrations_swapped: false,
            }),
            {status: 200, headers: {'Content-Type': 'application/json'}},
          );
        }
        return new Response(
          JSON.stringify({
            ok: true,
            action: 'moved',
            source_stable_key: 'cam/old',
            target_stable_key: 'cam/new',
            camera_name: 'Front_Left',
            calibrations_copied: 1,
          }),
          {status: 200, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response('{}', {status: 404});
    }) as typeof fetch;

    try {
      const transport = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        statePollMs: 0,
        wsSilenceTimeoutMs: 0,
      });

      const moved = await transport.rebindCamera('cam/old', 'cam/new', true);
      expect(moved).toEqual({
        ok: true,
        action: 'moved',
        source_stable_key: 'cam/old',
        target_stable_key: 'cam/new',
        camera_name: 'Front_Left',
        calibrations_copied: 1,
      });

      mode = 'swapped';
      const swapped = await transport.rebindCamera('cam/a', 'cam/b', false);
      expect(swapped.action).toBe('swapped');
      expect(swapped.calibrations_swapped).toBe(false);

      mode = 'locked';
      await expect(transport.rebindCamera('cam/a', 'cam/b', true)).rejects.toMatchObject({
        name: 'TransportError',
        status: 423,
        locked: true,
      });

      mode = 'bad_request';
      await expect(transport.rebindCamera('cam/a', 'cam/offline', true)).rejects.toMatchObject({
        name: 'TransportError',
        status: 400,
      });

      mode = 'not_found';
      await expect(transport.rebindCamera('cam/missing', 'cam/b', true)).rejects.toMatchObject({
        name: 'TransportError',
        status: 404,
      });

      const rebindCalls = calls
        .filter((c) => c.url.includes('/rebind'))
        .map((c) => `${c.method} ${c.url} ${c.body}`);
      expect(rebindCalls).toEqual([
        'POST http://127.0.0.1:5805/api/cameras/cam%2Fold/rebind {"target_stable_key":"cam/new","include_calibrations":true}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2Fa/rebind {"target_stable_key":"cam/b","include_calibrations":false}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2Fa/rebind {"target_stable_key":"cam/b","include_calibrations":true}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2Fa/rebind {"target_stable_key":"cam/offline","include_calibrations":true}',
        'POST http://127.0.0.1:5805/api/cameras/cam%2Fmissing/rebind {"target_stable_key":"cam/b","include_calibrations":true}',
      ]);
      // Best-effort /api/state refresh was triggered after both successful rebinds.
      expect(calls.filter((c) => c.url.endsWith('/api/state')).length).toBe(2);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('keeps AbortController armed through body reads, wraps malformed JSON, times out hung CONNECTING WS, and ignores stale sessionGen callbacks', async () => {
    const origFetch = globalThis.fetch;
    const origWs = globalThis.WebSocket;
    try {
      // 1. Body-read timeout keeps AbortController armed past initial fetch() resolve.
      globalThis.fetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
        return {
          ok: true,
          status: 200,
          statusText: 'OK',
          text: () =>
            new Promise<string>((_resolve, reject) => {
              init?.signal?.addEventListener('abort', () => {
                const err = new Error('aborted');
                err.name = 'AbortError';
                reject(err);
              });
            }),
        } as unknown as Response;
      }) as typeof fetch;

      const tTimeout = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        requestTimeoutMs: 40,
      });
      await expect(tTimeout.refreshState()).rejects.toMatchObject({
        name: 'TransportError',
        status: 0,
      });

      // 2. Malformed JSON response body wraps cleanly into TransportError (not raw SyntaxError).
      globalThis.fetch = (async () =>
        ({
          ok: true,
          status: 200,
          statusText: 'OK',
          text: async () => '{truncated-json',
        }) as unknown as Response) as typeof fetch;
      await expect(tTimeout.refreshState()).rejects.toMatchObject({
        name: 'TransportError',
        status: 400,
      });

      // 3. Hung WebSocket.CONNECTING times out via checkWsSilence() and ignores array snapshots.
      class ConnectingWs {
        static readonly CONNECTING = 0;
        static readonly OPEN = 1;
        readyState = 0;
        binaryType = 'blob';
        onopen: (() => void) | null = null;
        onmessage: ((ev: MessageEvent) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        closed = false;
        send() {}
        close() {
          this.closed = true;
        }
      }
      const createdSocks: ConnectingWs[] = [];
      globalThis.WebSocket = class extends ConnectingWs {
        constructor(_url: string) {
          super();
          createdSocks.push(this);
        }
      } as unknown as typeof WebSocket;

      let resolveStalePoll: ((v: Response) => void) | null = null;
      let fetchCalls = 0;
      globalThis.fetch = (() => {
        fetchCalls += 1;
        if (fetchCalls === 1) {
          return new Promise<Response>((resolve) => {
            resolveStalePoll = resolve;
          });
        }
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: 'OK',
          text: async () => JSON.stringify({cameras: [], match_lock: false}),
        } as unknown as Response);
      }) as typeof fetch;

      const tWs = new LiveVisionTransport({
        httpBaseUrl: 'http://127.0.0.1:5805',
        wsSilenceTimeoutMs: 2000,
        statePollMs: 0,
      });
      const session1Snapshots: unknown[] = [];
      const session2Snapshots: unknown[] = [];
      tWs.start({
        onSnapshot: (s) => session1Snapshots.push(s),
        onPacket: () => {},
        onConnectionChange: () => {},
      });
      // Immediately stop and restart with session 2 before session 1's fetch resolves.
      tWs.stop();
      tWs.start({
        onSnapshot: (s) => session2Snapshots.push(s),
        onPacket: () => {},
        onConnectionChange: () => {},
      });
      // Resolve stale session 1 poll -> must NOT deliver into session 2!
      resolveStalePoll!({
        ok: true,
        status: 200,
        statusText: 'OK',
        text: async () => JSON.stringify({cameras: [], match_lock: true}),
      } as unknown as Response);
      await new Promise((r) => setTimeout(r, 20));
      expect(session1Snapshots).toHaveLength(0);
      expect(session2Snapshots.every((s) => !(s as {match_lock?: boolean}).match_lock)).toBe(true);

      const sock = createdSocks[createdSocks.length - 1]!;
      expect(tWs.checkWsSilence(performance.now() + 1000)).toBe(false);
      expect(tWs.checkWsSilence(performance.now() + 6000)).toBe(true);
      expect(sock.closed).toBe(true);

      // Array snapshot in WS 'state' message must be ignored.
      const beforeCount = session2Snapshots.length;
      const openSock = createdSocks[createdSocks.length - 1]!;
      openSock.onmessage?.({
        data: JSON.stringify({type: 'state', snapshot: []}),
      } as MessageEvent);
      expect(session2Snapshots.length).toBe(beforeCount);

      tWs.stop();
    } finally {
      globalThis.fetch = origFetch;
      globalThis.WebSocket = origWs;
    }
  });
});
