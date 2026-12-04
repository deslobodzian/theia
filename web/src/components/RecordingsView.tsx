import {useEffect, useState} from 'react';
import type {RecordedEntry} from '../types';

interface Props {
  refreshTrigger: number;
}

export function RecordingsView({refreshTrigger}: Props) {
  const [entries, setEntries] = useState<RecordedEntry[]>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [loading, setLoading] = useState(false);

  async function loadList() {
    setLoading(true);
    try {
      const res = await fetch('/api/recordings');
      if (res.ok) {
        const data = (await res.json()) as RecordedEntry[];
        setEntries(data.reverse());
        setSelectedIdx(0);
      }
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadList();
  }, [refreshTrigger]);

  const current = entries[selectedIdx] ?? null;
  const meta = current?.metadata ?? {};
  const detections = Array.isArray(meta.detections)
    ? (meta.detections as Record<string, unknown>[])
    : [];
  const width = Number(meta.width ?? 1280);
  const height = Number(meta.height ?? 720);

  return (
    <section className="panel recordings-panel" aria-labelledby="rec-heading">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 id="rec-heading">Recorded Frame Archive (v2 Schema)</h2>
          <span className="meta-pill">{entries.length} snapshots</span>
        </div>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() => void loadList()}
        >
          {loading ? 'Refreshing…' : 'Refresh'}
        </button>
      </div>

      {entries.length === 0 ? (
        <p className="helper-copy">
          No recorded frames yet. Click <strong>Capture Snapshot</strong> in the Live view
          or enable Auto-Record to inspect detector-agnostic v2 sidecars here.
        </p>
      ) : (
        <div className="recordings-grid">
          <ul className="rec-list" aria-label="Recorded frames">
            {entries.map((e, idx) => (
              <li key={e.id}>
                <button
                  type="button"
                  className={idx === selectedIdx ? 'rec-item rec-item-active' : 'rec-item'}
                  aria-current={idx === selectedIdx ? 'true' : undefined}
                  onClick={() => setSelectedIdx(idx)}
                >
                  <span className="rec-id">{e.id}</span>
                  <span className="rec-sub">
                    {String(e.metadata.backend ?? 'vision')} &middot;{' '}
                    {Array.isArray(e.metadata.detections) ? e.metadata.detections.length : 0} tags
                  </span>
                </button>
              </li>
            ))}
          </ul>

          {current && (
            <div className="rec-inspector">
              <div className="viewport-stage">
                <img
                  src={current.image_url}
                  alt={`Recorded frame ${current.id}`}
                  className="viewport-canvas"
                />
                <svg
                  className="viewport-overlay"
                  viewBox={`0 0 ${width} ${height}`}
                  role="img"
                  aria-label={`Saved detections overlay for frame ${current.id}`}
                >
                  {detections.map((d, i) => {
                    const c = d.corners_px as number[] | undefined;
                    if (!c || c.length < 8) return null;
                    const pts = `${c[0]},${c[1]} ${c[2]},${c[3]} ${c[4]},${c[5]} ${c[6]},${c[7]}`;
                    return (
                      <g
                        key={i}
                        className={d.valid ? 'det-tag det-tag-valid' : 'det-tag det-tag-rejected'}
                      >
                        <polygon points={pts} />
                      </g>
                    );
                  })}
                </svg>
              </div>
              <div className="rec-meta-cards">
                <div>
                  <h3>Detector (Open v2 Bag)</h3>
                  <pre className="code-snippet">
                    {JSON.stringify(meta.detector ?? {}, null, 2)}
                  </pre>
                </div>
                <div>
                  <h3>Intrinsics (Model-Agnostic)</h3>
                  <pre className="code-snippet">
                    {JSON.stringify(meta.intrinsics ?? {}, null, 2)}
                  </pre>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
