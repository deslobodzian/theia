import {useEffect, useId, useRef, useState} from 'react';
import {
  clampCpuThreads,
  clampDecisionMargin,
  clampMaxHamming,
  clampMinTagPx,
  clampQuadDecimate,
  clampQuadSigmaPx,
  MAX_CPU_THREADS,
  MAX_DECISION_MARGIN,
  MAX_HAMMING_BITS,
  MAX_QUAD_DECIMATE,
  MAX_QUAD_SIGMA_PX,
  MAX_TAG_SIZE_PX,
  MIN_CPU_THREADS,
  MIN_DECISION_MARGIN,
  MIN_HAMMING_BITS,
  MIN_QUAD_DECIMATE,
  MIN_QUAD_SIGMA_PX,
  MIN_TAG_SIZE_PX,
  QUAD_DECIMATE_STEP,
  QUAD_SIGMA_STEP_PX,
  type CameraConfigPatch,
  type CameraState,
} from '../types';
import {IconAlertTriangle} from './Icons';

interface DetectionTabProps {
  camera: CameraState;
  disabled: boolean;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<void>;
}

const GPU_PIPELINE_MODES = [
  {value: 'dense', label: 'Dense AprilTag3 (Full-Frame)'},
  {value: 'sparse', label: 'Sparse Megakernel (Low Power)'},
] as const;

const GPU_ROI_MODES = [
  {value: 'auto_tile', label: 'Auto Tile Filter (Default)'},
  {value: 'direct_esm', label: 'Direct ESM Tracking'},
  {value: 'temporal', label: 'Temporal Tracking'},
  {value: 'disabled', label: 'Disabled (Full Frame)'},
] as const;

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
  const gpuPipelineId = useId();
  const gpuRoiId = useId();
  const minTagPxId = useId();
  const quadSigmaId = useId();
  const cpuThreadsId = useId();
  const contig3BitId = useId();

  const [busy, setBusy] = useState(false);
  const det = camera.detector;
  const [decimateDraft, setDecimateDraft] = useState(() =>
    clampQuadDecimate(det.quad_decimate),
  );
  const [marginDraft, setMarginDraft] = useState(() =>
    clampDecisionMargin(det.min_decision_margin),
  );
  const [hammingDraft, setHammingDraft] = useState(() =>
    clampMaxHamming(det.max_hamming),
  );
  const [minTagPxDraft, setMinTagPxDraft] = useState(() =>
    clampMinTagPx(det.min_tag_px),
  );
  const [quadSigmaDraft, setQuadSigmaDraft] = useState(() =>
    clampQuadSigmaPx(det.quad_sigma),
  );
  const [cpuThreadsDraft, setCpuThreadsDraft] = useState(() =>
    clampCpuThreads(det.cpu_threads),
  );
  const draggingRef = useRef<
    'decimate' | 'margin' | 'hamming' | 'min_tag_px' | 'quad_sigma' | 'cpu_threads' | null
  >(null);

  useEffect(() => {
    if (draggingRef.current !== 'decimate') {
      setDecimateDraft(clampQuadDecimate(det.quad_decimate));
    }
  }, [camera.stable_key, det.quad_decimate]);

  useEffect(() => {
    if (draggingRef.current !== 'margin') {
      setMarginDraft(clampDecisionMargin(det.min_decision_margin));
    }
  }, [camera.stable_key, det.min_decision_margin]);

  useEffect(() => {
    if (draggingRef.current !== 'hamming') {
      setHammingDraft(clampMaxHamming(det.max_hamming));
    }
  }, [camera.stable_key, det.max_hamming]);

  useEffect(() => {
    if (draggingRef.current !== 'min_tag_px') {
      setMinTagPxDraft(clampMinTagPx(det.min_tag_px));
    }
  }, [camera.stable_key, det.min_tag_px]);

  useEffect(() => {
    if (draggingRef.current !== 'quad_sigma') {
      setQuadSigmaDraft(clampQuadSigmaPx(det.quad_sigma));
    }
  }, [camera.stable_key, det.quad_sigma]);

  useEffect(() => {
    if (draggingRef.current !== 'cpu_threads') {
      setCpuThreadsDraft(clampCpuThreads(det.cpu_threads));
    }
  }, [camera.stable_key, det.cpu_threads]);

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
            min={MIN_HAMMING_BITS}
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

      <details className="advanced-disclosure">
        <summary className="advanced-disclosure-summary">
          Advanced Detector Settings
        </summary>
        <div className="advanced-disclosure-body stack-md">
          <div className="grid-2">
            <div className="field-group">
              <label htmlFor={gpuPipelineId} className="field-label">
                GPU Pipeline Mode
              </label>
              <span className="field-hint">
                Metal GPU quad extraction mode (ignored on CPU backend).
              </span>
              <select
                id={gpuPipelineId}
                name="gpu_pipeline_mode"
                className="field-select"
                value={det.gpu_pipeline_mode}
                disabled={disabled || busy}
                onChange={(e) =>
                  void patchDet({gpu_pipeline_mode: e.target.value})
                }
              >
                {GPU_PIPELINE_MODES.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <label htmlFor={gpuRoiId} className="field-label">
                GPU ROI / Tracking Mode
              </label>
              <span className="field-hint">
                Controls Metal tile filtering and frame-to-frame tag tracking (ignored on CPU backend).
              </span>
              <select
                id={gpuRoiId}
                name="gpu_roi_mode"
                className="field-select"
                value={det.gpu_roi_mode}
                disabled={disabled || busy}
                onChange={(e) => void patchDet({gpu_roi_mode: e.target.value})}
              >
                {GPU_ROI_MODES.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
                {det.gpu_roi_mode === 'external' && (
                  <option value="external">External Mask</option>
                )}
              </select>
            </div>
          </div>

          <div className="field-group">
            <div className="field-label">
              <label htmlFor={minTagPxId}>Min Tag Size (px)</label>
              <output htmlFor={minTagPxId} className="mono">
                {minTagPxDraft} px
              </output>
            </div>
            <span className="field-hint">
              Rejects tiny distant tag quads smaller than this edge length ({MIN_TAG_SIZE_PX}–{MAX_TAG_SIZE_PX} px).
            </span>
            <input
              id={minTagPxId}
              name="min_tag_px"
              type="range"
              className="field-range"
              min={MIN_TAG_SIZE_PX}
              max={MAX_TAG_SIZE_PX}
              step={1}
              value={minTagPxDraft}
              disabled={disabled}
              onPointerDown={() => {
                draggingRef.current = 'min_tag_px';
              }}
              onChange={(e) =>
                setMinTagPxDraft(clampMinTagPx(Number(e.target.value)))
              }
              onPointerUp={() => {
                draggingRef.current = null;
                if (minTagPxDraft !== det.min_tag_px) {
                  void patchDet({min_tag_px: minTagPxDraft});
                }
              }}
              onKeyUp={() => {
                if (minTagPxDraft !== det.min_tag_px) {
                  void patchDet({min_tag_px: minTagPxDraft});
                }
              }}
              onBlur={() => {
                if (draggingRef.current === 'min_tag_px') {
                  draggingRef.current = null;
                  if (minTagPxDraft !== det.min_tag_px) {
                    void patchDet({min_tag_px: minTagPxDraft});
                  }
                }
              }}
            />
          </div>

          <div className="field-group">
            <div className="field-label">
              <label htmlFor={quadSigmaId}>Gaussian Pre-Blur (Quad Sigma)</label>
              <output htmlFor={quadSigmaId} className="mono">
                {quadSigmaDraft.toFixed(1)} px
              </output>
            </div>
            <span className="field-hint">
              Applies Gaussian blur before quad segmentation to reduce sensor noise ({MIN_QUAD_SIGMA_PX.toFixed(1)}–{MAX_QUAD_SIGMA_PX.toFixed(1)} px; 0.0 = off).
            </span>
            <input
              id={quadSigmaId}
              name="quad_sigma"
              type="range"
              className="field-range"
              min={MIN_QUAD_SIGMA_PX}
              max={MAX_QUAD_SIGMA_PX}
              step={QUAD_SIGMA_STEP_PX}
              value={quadSigmaDraft}
              disabled={disabled}
              onPointerDown={() => {
                draggingRef.current = 'quad_sigma';
              }}
              onChange={(e) =>
                setQuadSigmaDraft(clampQuadSigmaPx(Number(e.target.value)))
              }
              onPointerUp={() => {
                draggingRef.current = null;
                if (quadSigmaDraft !== det.quad_sigma) {
                  void patchDet({quad_sigma: quadSigmaDraft});
                }
              }}
              onKeyUp={() => {
                if (quadSigmaDraft !== det.quad_sigma) {
                  void patchDet({quad_sigma: quadSigmaDraft});
                }
              }}
              onBlur={() => {
                if (draggingRef.current === 'quad_sigma') {
                  draggingRef.current = null;
                  if (quadSigmaDraft !== det.quad_sigma) {
                    void patchDet({quad_sigma: quadSigmaDraft});
                  }
                }
              }}
            />
          </div>

          <div className="field-group">
            <div className="field-label">
              <label htmlFor={cpuThreadsId}>CPU Worker Threads</label>
              <output htmlFor={cpuThreadsId} className="mono">
                {cpuThreadsDraft}
              </output>
            </div>
            <span className="field-hint">
              Worker thread count used by the CPU AprilTag3 backend ({MIN_CPU_THREADS}–{MAX_CPU_THREADS}).
            </span>
            <input
              id={cpuThreadsId}
              name="cpu_threads"
              type="range"
              className="field-range"
              min={MIN_CPU_THREADS}
              max={MAX_CPU_THREADS}
              step={1}
              value={cpuThreadsDraft}
              disabled={disabled}
              onPointerDown={() => {
                draggingRef.current = 'cpu_threads';
              }}
              onChange={(e) =>
                setCpuThreadsDraft(clampCpuThreads(Number(e.target.value)))
              }
              onPointerUp={() => {
                draggingRef.current = null;
                if (cpuThreadsDraft !== det.cpu_threads) {
                  void patchDet({cpu_threads: cpuThreadsDraft});
                }
              }}
              onKeyUp={() => {
                if (cpuThreadsDraft !== det.cpu_threads) {
                  void patchDet({cpu_threads: cpuThreadsDraft});
                }
              }}
              onBlur={() => {
                if (draggingRef.current === 'cpu_threads') {
                  draggingRef.current = null;
                  if (cpuThreadsDraft !== det.cpu_threads) {
                    void patchDet({cpu_threads: cpuThreadsDraft});
                  }
                }
              }}
            />
          </div>

          <div className="field-group">
            <label className="check-label" htmlFor={contig3BitId}>
              <input
                id={contig3BitId}
                name="allow_contiguous_3bit"
                type="checkbox"
                checked={Boolean(det.allow_contiguous_3bit)}
                disabled={disabled || busy}
                onChange={(e) =>
                  void patchDet({allow_contiguous_3bit: e.target.checked})
                }
              />
              <span>Allow Contiguous 3-Bit Error Correction</span>
            </label>
            <span className="field-hint">
              Permits decoding when 3 bit errors are adjacent in the tag grid; disable for stricter false-positive rejection.
            </span>
          </div>
        </div>
      </details>
    </div>
  );
}
