import {useCallback, useEffect, useState} from 'react';
import {CameraViewport} from './components/CameraViewport';
import {ControlsSidebar} from './components/ControlsSidebar';
import {DetectionsTable} from './components/DetectionsTable';
import {FieldMap} from './components/FieldMap';
import {RecordingsView} from './components/RecordingsView';
import {
  decodeVis1Packet,
  type OverlayOptions,
  type StatusPayload,
  type StreamPacket,
} from './types';

type ActiveTab = 'live' | 'recordings';

export function App() {
  const [tab, setTab] = useState<ActiveTab>('live');
  const [status, setStatus] = useState<StatusPayload | null>(null);
  const [packet, setPacket] = useState<StreamPacket | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [selectedTagId, setSelectedTagId] = useState<number | null>(null);
  const [recVersion, setRecVersion] = useState(0);
  const [announcement, setAnnouncement] = useState('');
  const [overlays, setOverlays] = useState<OverlayOptions>({
    showQuads: true,
    showCornerIndices: true,
    showTagIds: true,
    showRejected: true,
    showObjects: true,
    showCrosshair: true,
  });

  const refreshStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/status');
      if (res.ok) {
        setStatus((await res.json()) as StatusPayload);
      }
    } catch {
      // Server may be starting
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(() => void refreshStatus(), 4000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let retryTimer = 0;

    function connect() {
      if (closed) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      ws = new WebSocket(`${proto}//${window.location.host}/ws`);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) retryTimer = window.setTimeout(connect, 1000);
      };
      ws.onmessage = (ev) => {
        if (ev.data instanceof ArrayBuffer) {
          const decoded = decodeVis1Packet(ev.data);
          if (decoded) setPacket(decoded);
        }
      };
    }

    connect();
    return () => {
      closed = true;
      window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  const handleUpdateConfig = useCallback(
    async (patch: Record<string, unknown>) => {
      const res = await fetch('/api/cameras/0/config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        setStatus((await res.json()) as StatusPayload);
        setAnnouncement('Updated vision pipeline settings.');
      }
    },
    [],
  );

  const handleUpdateNt4 = useCallback(
    async (patch: Record<string, unknown>) => {
      const res = await fetch('/api/nt4', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        setStatus((await res.json()) as StatusPayload);
        setAnnouncement('Updated NetworkTables 4.1 configuration.');
      }
    },
    [],
  );

  const handleCaptureSnapshot = useCallback(async () => {
    const res = await fetch('/api/cameras/0/snapshot', {method: 'POST'});
    if (res.ok) {
      setRecVersion((v) => v + 1);
      setAnnouncement('Saved frame snapshot and v2 JSON sidecar.');
    }
  }, []);

  const toggleOverlay = useCallback((key: keyof OverlayOptions) => {
    setOverlays((prev) => ({...prev, [key]: !prev[key]}));
  }, []);

  const tel = packet?.telemetry;
  const res = packet?.result;
  const ntConnected = packet?.nt4_connected ?? status?.nt4.connected ?? false;
  const ntFrames = packet?.nt4_frames ?? status?.nt4.frames_published ?? 0;

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" aria-hidden="true" />
          <h1>Vision Console</h1>
          <span className="meta-pill">
            {status?.gpu_available ? 'Apple Metal GPU' : 'CPU Backend'}
          </span>
        </div>

        <nav className="view-nav" aria-label="Primary">
          <button
            type="button"
            className={tab === 'live' ? 'nav-btn nav-btn-active' : 'nav-btn'}
            aria-current={tab === 'live' ? 'page' : undefined}
            onClick={() => setTab('live')}
          >
            Live Detections
          </button>
          <button
            type="button"
            className={tab === 'recordings' ? 'nav-btn nav-btn-active' : 'nav-btn'}
            aria-current={tab === 'recordings' ? 'page' : undefined}
            onClick={() => {
              setTab('recordings');
              setRecVersion((v) => v + 1);
            }}
          >
            Recordings ({packet?.recording_count ?? status?.recording.frames_written ?? 0})
          </button>
        </nav>

        <div className="hud-badges" aria-label="Runtime status">
          <span className={wsConnected ? 'status-chip status-ok' : 'status-chip status-bad'}>
            {wsConnected ? 'Stream Live' : 'Disconnected'}
          </span>
          <span className={ntConnected ? 'status-chip status-ok' : 'status-chip status-muted'}>
            NT4 {ntConnected ? 'Linked' : 'Idle'}
          </span>
        </div>
      </header>

      <div className="kpi-strip" aria-label="Live performance metrics">
        <div className="kpi-card">
          <span className="kpi-label">Throughput</span>
          <strong className="kpi-value">
            {tel ? `${tel.fps.toFixed(1)} FPS` : '—'}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">GPU Detect</span>
          <strong className="kpi-value">
            {res && res.gpu_us > 0 ? `${(res.gpu_us / 1000).toFixed(2)} ms` : 'CPU'}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Pipeline Total</span>
          <strong className="kpi-value">
            {res ? `${(res.process_us / 1000).toFixed(2)} ms` : '—'}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Valid Tags</span>
          <strong className="kpi-value">
            {tel ? `${tel.visible_tag_count}` : '—'}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Objects</span>
          <strong className="kpi-value">{res ? res.objects.length : '—'}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Dropped</span>
          <strong className="kpi-value">{tel ? tel.frames_dropped : '—'}</strong>
        </div>
      </div>

      <div className="workspace-grid">
        <main id="main-content" tabIndex={-1} className="main-area">
          {tab === 'live' ? (
            <>
              <div className="visual-split">
                <CameraViewport
                  packet={packet}
                  overlays={overlays}
                  selectedTagId={selectedTagId}
                  onSelectTag={setSelectedTagId}
                  onToggleOverlay={toggleOverlay}
                  onCaptureSnapshot={() => void handleCaptureSnapshot()}
                />
                <FieldMap
                  field={status?.field ?? null}
                  pose={res?.pose ?? null}
                  truth={packet?.truth}
                  tags={res?.tags ?? []}
                  selectedTagId={selectedTagId}
                />
              </div>
              <DetectionsTable
                tags={res?.tags ?? []}
                objects={res?.objects ?? []}
                selectedTagId={selectedTagId}
                onSelectTag={setSelectedTagId}
              />
            </>
          ) : (
            <RecordingsView refreshTrigger={recVersion} />
          )}
        </main>

        <ControlsSidebar
          status={status}
          nt4Connected={ntConnected}
          nt4Frames={ntFrames}
          onUpdateConfig={handleUpdateConfig}
          onUpdateNt4={handleUpdateNt4}
        />
      </div>

      <div role="status" aria-live="polite" className="visually-hidden">
        {announcement}
      </div>
    </div>
  );
}
