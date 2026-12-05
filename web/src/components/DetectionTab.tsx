import {useId, useState} from 'react';
import type {CameraConfigPatch, CameraState} from '../types';

interface DetectionTabProps {
  camera: CameraState;
  disabled: boolean;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<void>;
}

const BACKENDS = [
  {
    value: 'auto',
    label: 'Auto (Apple Metal GPU / CPU fallback)',
    hint: 'Automatically uses Apple Silicon GPU when available.',
  },
  {
    value: 'esm',
    label: 'GPU Direct ESM Tracking',
    hint: 'Fastest Metal tracker for high-FPS continuous tag tracking.',
  },
  {
    value: 'sparse',
    label: 'GPU Sparse Quad Detect',
    hint: 'Balanced Metal GPU detection with low power draw.',
  },
  {
    value: 'metal',
    label: 'GPU Dense Metal',
    hint: 'Full-frame Metal GPU scan for maximum detection range.',
  },
  {
    value: 'cpu',
    label: 'CPU AprilTag3 Reference',
    hint: 'Standard CPU detector for debugging or comparison.',
  },
];

const TAG_FAMILIES = [
  {value: 'tag36h11', label: 'tag36h11 (Standard FRC 2024–2026)'},
  {value: 'tag16h5', label: 'tag16h5 (Legacy 2023)'},
  {value: 'tag25h9', label: 'tag25h9'},
  {value: 'tagStandard41h12', label: 'tagStandard41h12'},
];

export function DetectionTab({
  camera,
  disabled,
  onUpdateConfig,
}: DetectionTabProps) {
  const backendId = useId();
  const familyId = useId();
  const decimateId = useId();
  const marginId = useId();
  const hammingId = useId();
  const edgeId = useId();
  const photoId = useId();

  const [busy, setBusy] = useState(false);
  const det = camera.detector;

  async function patchDet(partial: Partial<CameraState['detector']>) {
    setBusy(true);
    try {
      await onUpdateConfig({detector: partial});
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="tabpanel-inner">
      <fieldset className="fieldset-box">
        <legend>AprilTag Detector Engine</legend>

        <div className="field-group">
          <label htmlFor={backendId} className="field-label">
            Compute Backend
          </label>
          <span className="field-hint">
            Chooses whether tag detection runs on the Mac mini Apple Metal GPU or CPU cores.
          </span>
          <select
            id={backendId}
            className="field-select"
            value={det.backend}
            disabled={disabled || busy}
            onChange={(e) => void patchDet({backend: e.target.value})}
          >
            {BACKENDS.map((b) => (
              <option key={b.value} value={b.value}>
                {b.label}
              </option>
            ))}
          </select>
        </div>

        <div className="field-group">
          <label htmlFor={familyId} className="field-label">
            AprilTag Family
          </label>
          <span className="field-hint">
            Must match the official game tags on the field (FRC uses tag36h11).
          </span>
          <select
            id={familyId}
            className="field-select mono"
            value={det.family}
            disabled={disabled || busy}
            onChange={(e) => void patchDet({family: e.target.value})}
          >
            {TAG_FAMILIES.map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </select>
        </div>
      </fieldset>

      <fieldset className="fieldset-box">
        <legend>Detection Tuning &amp; Filtering</legend>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={decimateId}>Quad Decimation</label>
            <output htmlFor={decimateId} className="mono">
              {det.quad_decimate.toFixed(1)}x
            </output>
          </div>
          <span className="field-hint">
            1.0x detects farthest tags; 2.0x runs faster by shrinking the initial quad search image.
          </span>
          <input
            id={decimateId}
            type="range"
            className="field-range"
            min={1}
            max={4}
            step={0.5}
            value={det.quad_decimate}
            disabled={disabled || busy}
            onChange={(e) => void patchDet({quad_decimate: Number(e.target.value)})}
          />
        </div>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={marginId}>Min Decision Margin</label>
            <output htmlFor={marginId} className="mono">
              {det.min_decision_margin.toFixed(0)}
            </output>
          </div>
          <span className="field-hint">
            Rejects low-contrast false positives (typical FRC sweet spot: 20–35).
          </span>
          <input
            id={marginId}
            type="range"
            className="field-range"
            min={0}
            max={100}
            step={1}
            value={det.min_decision_margin}
            disabled={disabled || busy}
            onChange={(e) =>
              void patchDet({min_decision_margin: Number(e.target.value)})
            }
          />
        </div>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={hammingId}>Max Hamming Error Bits</label>
            <output htmlFor={hammingId} className="mono">
              {det.max_hamming} bits
            </output>
          </div>
          <span className="field-hint">
            Keep at 0 or 1 to prevent misreading blurry banners as fake AprilTag IDs.
          </span>
          <input
            id={hammingId}
            type="range"
            className="field-range"
            min={0}
            max={3}
            step={1}
            value={det.max_hamming}
            disabled={disabled || busy}
            onChange={(e) => void patchDet({max_hamming: Number(e.target.value)})}
          />
        </div>
      </fieldset>

      <fieldset className="fieldset-box">
        <legend>Corner &amp; Pose Refinement</legend>

        <div className="field-group">
          <label className="check-label" htmlFor={edgeId}>
            <input
              id={edgeId}
              type="checkbox"
              checked={det.refine_edges}
              disabled={disabled || busy}
              onChange={(e) => void patchDet({refine_edges: e.target.checked})}
            />
            <span>Subpixel Edge Refinement</span>
          </label>
          <span className="field-hint">
            Sharpens tag corner coordinates to sub-pixel accuracy for tighter robot pose estimates.
          </span>
        </div>

        <div className="field-group">
          <label className="check-label" htmlFor={photoId}>
            <input
              id={photoId}
              type="checkbox"
              checked={det.refine_photometric_interior}
              disabled={disabled || busy}
              onChange={(e) =>
                void patchDet({refine_photometric_interior: e.target.checked})
              }
            />
            <span>Photometric Interior Refinement (Stage 6.5)</span>
          </label>
          <span className="field-hint">
            Aligns full tag interior intensity to stabilize distant or slightly motion-blurred tags.
          </span>
        </div>
      </fieldset>
    </div>
  );
}
