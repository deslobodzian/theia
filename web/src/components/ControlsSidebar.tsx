import {useEffect, useState, type FormEvent} from 'react';
import type {StatusPayload} from '../types';

interface Props {
  status: StatusPayload | null;
  nt4Connected: boolean;
  nt4Frames: number;
  onUpdateConfig: (patch: Record<string, unknown>) => Promise<void>;
  onUpdateNt4: (patch: Record<string, unknown>) => Promise<void>;
}

const BACKENDS = [
  {value: 'auto', label: 'Auto (Metal / CPU)'},
  {value: 'esm', label: 'GPU Direct ESM'},
  {value: 'sparse', label: 'GPU Sparse'},
  {value: 'metal', label: 'GPU Dense'},
  {value: 'cpu', label: 'CPU AprilTag3'},
];

const DISTORTIONS = [
  {value: 'pinhole', label: 'Pinhole'},
  {value: 'brown_conrady', label: 'Brown-Conrady'},
  {value: 'kannala_brandt', label: 'Kannala-Brandt Fisheye'},
];

export function ControlsSidebar({
  status,
  nt4Connected,
  nt4Frames,
  onUpdateConfig,
  onUpdateNt4,
}: Props) {
  const det = status?.detector;
  const cm = status?.camera_model;

  const [ntEnabled, setNtEnabled] = useState(true);
  const [ntHost, setNtHost] = useState('127.0.0.1');
  const [ntPort, setNtPort] = useState('5810');
  const [ntTeam, setNtTeam] = useState('0');
  const [ntPrefix, setNtPrefix] = useState('/vision');
  const [savingNt, setSavingNt] = useState(false);

  useEffect(() => {
    if (!status) return;
    setNtEnabled(status.nt4.enabled);
    setNtHost(status.nt4.server_host);
    setNtPort(String(status.nt4.server_port));
    setNtTeam(String(status.nt4.team_number));
    setNtPrefix(status.nt4.table_prefix);
  }, [status?.nt4.enabled, status?.nt4.server_host, status?.nt4.server_port, status?.nt4.team_number, status?.nt4.table_prefix]);

  async function handleNtSubmit(e: FormEvent) {
    e.preventDefault();
    setSavingNt(true);
    try {
      await onUpdateNt4({
        enabled: ntEnabled,
        server_host: ntHost.trim(),
        server_port: Number(ntPort) || 5810,
        team_number: Number(ntTeam) || 0,
        table_prefix: ntPrefix.trim() || '/vision',
      });
    } finally {
      setSavingNt(false);
    }
  }

  return (
    <aside className="sidebar" aria-label="Pipeline and transport controls">
      <section className="panel control-panel" aria-labelledby="pipeline-heading">
        <h2 id="pipeline-heading">Detection Pipeline</h2>

        <fieldset className="control-group">
          <legend>Detector Backend</legend>
          <div className="radio-grid">
            {BACKENDS.map((b) => (
              <label key={b.value} className="radio-card" htmlFor={`be-${b.value}`}>
                <input
                  id={`be-${b.value}`}
                  type="radio"
                  name="backend"
                  value={b.value}
                  checked={(det?.backend ?? 'auto') === b.value}
                  onChange={() =>
                    void onUpdateConfig({detector: {backend: b.value}})
                  }
                />
                <span>{b.label}</span>
              </label>
            ))}
          </div>
        </fieldset>

        <fieldset className="control-group">
          <legend>Camera Lens Model</legend>
          <div className="radio-grid">
            {DISTORTIONS.map((d) => (
              <label key={d.value} className="radio-card" htmlFor={`dm-${d.value}`}>
                <input
                  id={`dm-${d.value}`}
                  type="radio"
                  name="distortion"
                  value={d.value}
                  checked={(cm?.distortion_model ?? 'brown_conrady') === d.value}
                  onChange={() => void onUpdateConfig({distortion_model: d.value})}
                />
                <span>{d.label}</span>
              </label>
            ))}
          </div>
        </fieldset>

        <fieldset className="control-group">
          <legend>Refinement &amp; Detectors</legend>
          <div className="checkbox-stack">
            <label className="check-row" htmlFor="opt-photometric">
              <input
                id="opt-photometric"
                type="checkbox"
                checked={det?.refine_photometric_interior ?? false}
                onChange={(e) =>
                  void onUpdateConfig({
                    detector: {refine_photometric_interior: e.target.checked},
                  })
                }
              />
              <span>Stage 6.5 Photometric Refinement</span>
            </label>
            <label className="check-row" htmlFor="opt-refine-edges">
              <input
                id="opt-refine-edges"
                type="checkbox"
                checked={det?.refine_edges ?? true}
                onChange={(e) =>
                  void onUpdateConfig({
                    detector: {refine_edges: e.target.checked},
                  })
                }
              />
              <span>Subpixel Edge Refinement</span>
            </label>
            <label className="check-row" htmlFor="opt-demo-objects">
              <input
                id="opt-demo-objects"
                type="checkbox"
                checked={status?.demo_objects_enabled ?? true}
                onChange={(e) =>
                  void onUpdateConfig({demo_objects_enabled: e.target.checked})
                }
              />
              <span>Custom 2D Object Detector Hook</span>
            </label>
            <label className="check-row" htmlFor="opt-auto-record">
              <input
                id="opt-auto-record"
                type="checkbox"
                checked={status?.auto_record ?? false}
                onChange={(e) =>
                  void onUpdateConfig({auto_record: e.target.checked})
                }
              />
              <span>Auto-Record Sampled &amp; Rejected Frames</span>
            </label>
          </div>
        </fieldset>

        <div className="slider-stack">
          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="sl-margin">Min Decision Margin</label>
              <output htmlFor="sl-margin">
                {(det?.min_decision_margin ?? 18).toFixed(0)}
              </output>
            </div>
            <input
              id="sl-margin"
              type="range"
              min={0}
              max={100}
              step={1}
              value={det?.min_decision_margin ?? 18}
              onChange={(e) =>
                void onUpdateConfig({
                  detector: {min_decision_margin: Number(e.target.value)},
                })
              }
            />
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="sl-decimate">Quad Decimation</label>
              <output htmlFor="sl-decimate">
                {(det?.quad_decimate ?? 1).toFixed(1)}&times;
              </output>
            </div>
            <input
              id="sl-decimate"
              type="range"
              min={1}
              max={4}
              step={0.5}
              value={det?.quad_decimate ?? 1}
              onChange={(e) =>
                void onUpdateConfig({
                  detector: {quad_decimate: Number(e.target.value)},
                })
              }
            />
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="sl-hamming">Max Hamming Bits</label>
              <output htmlFor="sl-hamming">{det?.max_hamming ?? 1}</output>
            </div>
            <input
              id="sl-hamming"
              type="range"
              min={0}
              max={3}
              step={1}
              value={det?.max_hamming ?? 1}
              onChange={(e) =>
                void onUpdateConfig({
                  detector: {max_hamming: Number(e.target.value)},
                })
              }
            />
          </div>
        </div>
      </section>

      <section className="panel control-panel" aria-labelledby="nt4-heading">
        <div className="panel-header">
          <h2 id="nt4-heading">NetworkTables 4.1</h2>
          <span
            className={
              nt4Connected ? 'status-chip status-ok' : 'status-chip status-muted'
            }
          >
            {nt4Connected ? 'Connected' : 'Waiting'}
          </span>
        </div>

        <form onSubmit={(e) => void handleNtSubmit(e)} aria-labelledby="nt4-heading" className="nt-form">
          <label className="check-row" htmlFor="nt-enabled">
            <input
              id="nt-enabled"
              name="enabled"
              type="checkbox"
              checked={ntEnabled}
              onChange={(e) => setNtEnabled(e.target.checked)}
            />
            <span>Enable NT4 Publisher &amp; IMU Subscriber</span>
          </label>

          <div className="form-row">
            <label htmlFor="nt-host">Server Host / IP</label>
            <input
              id="nt-host"
              name="server_host"
              type="text"
              value={ntHost}
              onChange={(e) => setNtHost(e.target.value)}
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              placeholder="127.0.0.1 or leave empty for team IP"
            />
          </div>

          <div className="form-split">
            <div className="form-row">
              <label htmlFor="nt-team">FRC Team #</label>
              <input
                id="nt-team"
                name="team_number"
                type="text"
                inputMode="numeric"
                value={ntTeam}
                onChange={(e) => setNtTeam(e.target.value)}
              />
            </div>
            <div className="form-row">
              <label htmlFor="nt-port">Port</label>
              <input
                id="nt-port"
                name="server_port"
                type="text"
                inputMode="numeric"
                value={ntPort}
                onChange={(e) => setNtPort(e.target.value)}
              />
            </div>
          </div>

          <div className="form-row">
            <label htmlFor="nt-prefix">Table Prefix</label>
            <input
              id="nt-prefix"
              name="table_prefix"
              type="text"
              value={ntPrefix}
              onChange={(e) => setNtPrefix(e.target.value)}
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
            />
          </div>

          <div className="nt-metrics">
            <span>Frames pub: {nt4Frames}</span>
            <span>
              Offset: {status ? `${status.nt4.server_offset_us} µs` : '—'}
            </span>
          </div>

          <button type="submit" className="btn btn-primary" disabled={savingNt}>
            {savingNt ? 'Applying…' : 'Apply NT4 Settings'}
          </button>
        </form>
      </section>

      <section className="panel control-panel" aria-labelledby="talos-heading">
        <div className="panel-header">
          <h2 id="talos-heading">talOS Adapter</h2>
          <span className="status-chip status-ok">Sub-module Ready</span>
        </div>
        <p className="helper-copy">
          Consume <code>@talos_vision</code> from <code>adapters/talos/</code> to run
          zero-copy RTMS camera nodes publishing <code>geometry::PoseObservation</code> and{' '}
          <code>vision::VisionStatus</code>.
        </p>
        <pre className="code-snippet">
{`load("@talos_vision//:vision_node.bzl", "talos_vision_cameras")
talos_vision_cameras(
    name = "messages",
    cameras = ["front_left_camera", "front_right_camera"],
)`}
        </pre>
      </section>
    </aside>
  );
}
