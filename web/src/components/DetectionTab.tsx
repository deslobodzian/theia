import {useEffect, useId, useRef, useState} from 'react';
import {clampMaxHamming, MAX_HAMMING_BITS, type CameraConfigPatch, type CameraState} from '../types';
import {IconAlertTriangle} from './Icons';

interface DetectionTabProps {
  camera: CameraState;
  disabled: boolean;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<void>;
}

// AprilTag detector UI slider bounds (matches core/pipeline.cc validation limits).
const MIN_QUAD_DECIMATE = 1;
const MAX_QUAD_DECIMATE = 8;
const QUAD_DECIMATE_STEP = 0.5;
const MIN_DECISION_MARGIN = 0;
const MAX_DECISION_MARGIN = 200;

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
  const [decimateDraft, setDecimateDraft] = useState(det.quad_decimate);
  const [marginDraft, setMarginDraft] = useState(det.min_decision_margin);
  const [hammingDraft, setHammingDraft] = useState(clampMaxHamming(det.max_hamming));
  const draggingRef = useRef<'decimate' | 'margin' | 'hamming' | null>(null);

  useEffect(() => {
    if (draggingRef.current !== 'decimate') setDecimateDraft(det.quad_decimate);
  }, [camera.stable_key, det.quad_decimate]);

  useEffect(() => {
    if (draggingRef.current !== 'margin') setMarginDraft(det.min_decision_margin);
  }, [camera.stable_key, det.min_decision_margin]);

  useEffect(() => {
    if (draggingRef.current !== 'hamming') {
      setHammingDraft(clampMaxHamming(det.max_hamming));
    }
  }, [camera.stable_key, det.max_hamming]);

  async function patchDet(partial: Partial<CameraState['detector']>) {
    setBusy(true);
    try {
      await onUpdateConfig({detector: partial});
    } finally {
      setBusy(false);
    }
  }

  const latestRes = camera.latest_result;
  const hasHighAmbWarn = Boolean(
    latestRes?.high_ambiguity_warning || latestRes?.pose_trust === 'high_ambiguity',
  );

  return (
    <div className="tabpanel-inner">
      {hasHighAmbWarn && latestRes && (
        <div className="alert-banner alert-banner-warn" role="status">
          <span className="alert-icon">
            <IconAlertTriangle size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              High Ambiguity Warning (ratio {latestRes.pose.ambiguity_ratio.toFixed(2)})
            </span>
            <p className="alert-detail">
              Current detections show elevated IPPE ambiguity. Lowering quad decimation or enabling Subpixel Edge / Photometric Interior refinement can improve corner stability.
            </p>
          </div>
        </div>
      )}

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
              {decimateDraft.toFixed(1)}x
            </output>
          </div>
          <span className="field-hint">
            1.0x detects farthest tags; higher values run faster by shrinking the initial quad search image (1.0–8.0x).
          </span>
          <input
            id={decimateId}
            type="range"
            className="field-range"
            min={MIN_QUAD_DECIMATE}
            max={MAX_QUAD_DECIMATE}
            step={QUAD_DECIMATE_STEP}
            value={decimateDraft}
            disabled={disabled}
            onPointerDown={() => {
              draggingRef.current = 'decimate';
            }}
            onChange={(e) => setDecimateDraft(Number(e.target.value))}
            onPointerUp={() => {
              draggingRef.current = null;
              if (decimateDraft !== det.quad_decimate) {
                void patchDet({quad_decimate: decimateDraft});
              }
            }}
            onKeyUp={() => {
              if (decimateDraft !== det.quad_decimate) {
                void patchDet({quad_decimate: decimateDraft});
              }
            }}
            onBlur={() => {
              if (draggingRef.current === 'decimate') {
                draggingRef.current = null;
                if (decimateDraft !== det.quad_decimate) {
                  void patchDet({quad_decimate: decimateDraft});
                }
              }
            }}
          />
        </div>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={marginId}>Min Decision Margin</label>
            <output htmlFor={marginId} className="mono">
              {marginDraft.toFixed(0)}
            </output>
          </div>
          <span className="field-hint">
            Rejects low-contrast false positives (0–200; typical FRC sweet spot: 20–35).
          </span>
          <input
            id={marginId}
            type="range"
            className="field-range"
            min={MIN_DECISION_MARGIN}
            max={MAX_DECISION_MARGIN}
            step={1}
            value={marginDraft}
            disabled={disabled}
            onPointerDown={() => {
              draggingRef.current = 'margin';
            }}
            onChange={(e) => setMarginDraft(Number(e.target.value))}
            onPointerUp={() => {
              draggingRef.current = null;
              if (marginDraft !== det.min_decision_margin) {
                void patchDet({min_decision_margin: marginDraft});
              }
            }}
            onKeyUp={() => {
              if (marginDraft !== det.min_decision_margin) {
                void patchDet({min_decision_margin: marginDraft});
              }
            }}
            onBlur={() => {
              if (draggingRef.current === 'margin') {
                draggingRef.current = null;
                if (marginDraft !== det.min_decision_margin) {
                  void patchDet({min_decision_margin: marginDraft});
                }
              }
            }}
          />
        </div>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={hammingId}>Max Hamming Error Bits</label>
            <output htmlFor={hammingId} className="mono">
              {hammingDraft} bits
            </output>
          </div>
          <span className="field-hint">
            Keep at 0 or 1 to prevent misreading blurry banners as fake AprilTag IDs (0–3 bits).
          </span>
          <input
            id={hammingId}
            type="range"
            className="field-range"
            min={0}
            max={MAX_HAMMING_BITS}
            step={1}
            value={hammingDraft}
            disabled={disabled}
            onPointerDown={() => {
              draggingRef.current = 'hamming';
            }}
            onChange={(e) => setHammingDraft(Number(e.target.value))}
            onPointerUp={() => {
              draggingRef.current = null;
              if (hammingDraft !== det.max_hamming) {
                void patchDet({max_hamming: hammingDraft});
              }
            }}
            onKeyUp={() => {
              if (hammingDraft !== det.max_hamming) {
                void patchDet({max_hamming: hammingDraft});
              }
            }}
            onBlur={() => {
              if (draggingRef.current === 'hamming') {
                draggingRef.current = null;
                if (hammingDraft !== det.max_hamming) {
                  void patchDet({max_hamming: hammingDraft});
                }
              }
            }}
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
