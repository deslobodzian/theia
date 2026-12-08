import {afterEach, describe, expect, it, vi} from 'vitest';
import {LiveVisionTransport} from './visionClient';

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
});
