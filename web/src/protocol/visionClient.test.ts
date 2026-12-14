import {afterEach, describe, expect, it, vi} from 'vitest';
import {ReplayVisionTransport, sha256HexSync} from '../mock/replayTransport';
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
});
