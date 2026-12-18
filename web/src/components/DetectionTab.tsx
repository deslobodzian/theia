import {memo, useId, useState} from 'react';
import {
  clampCpuThreads,
  clampDecisionMargin,
  clampHighAmbiguityWarn,
  clampMaxHamming,
  clampMaxReprojErrorPx,
  clampMaxSingleTagAmbiguity,
  clampMaxTagRangeM,
  clampMinTagPx,
  clampQuadDecimate,
  clampQuadSigmaPx,
  clampSingleTagTrustScale,
  DEFAULT_HIGH_AMBIGUITY_WARN,
  DEFAULT_MAX_REPROJ_ERROR_PX,
  DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
  DEFAULT_MAX_TAG_RANGE_M,
  DEFAULT_SINGLE_TAG_TRUST_SCALE,
  HIGH_AMBIGUITY_WARN_STEP,
  MAX_CPU_THREADS,
  MAX_DECISION_MARGIN,
  MAX_HAMMING_BITS,
  MAX_HIGH_AMBIGUITY_WARN,
  MAX_MAX_REPROJ_ERROR_PX,
  MAX_MAX_TAG_RANGE_M,
  MAX_QUAD_DECIMATE,
  MAX_QUAD_SIGMA_PX,
  MAX_REPROJ_ERROR_STEP_PX,
  MAX_SINGLE_TAG_AMBIGUITY,
  MAX_SINGLE_TAG_TRUST_SCALE,
  MAX_TAG_RANGE_STEP_M,
  MAX_TAG_SIZE_PX,
  MIN_CPU_THREADS,
  MIN_DECISION_MARGIN,
  MIN_HAMMING_BITS,
  MIN_HIGH_AMBIGUITY_WARN,
  MIN_MAX_REPROJ_ERROR_PX,
  MIN_MAX_TAG_RANGE_M,
  MIN_QUAD_DECIMATE,
  MIN_QUAD_SIGMA_PX,
  MIN_SINGLE_TAG_AMBIGUITY,
  MIN_SINGLE_TAG_TRUST_SCALE,
  MIN_TAG_SIZE_PX,
  QUAD_DECIMATE_STEP,
  QUAD_SIGMA_STEP_PX,
  SINGLE_TAG_AMBIGUITY_STEP,
  SINGLE_TAG_TRUST_SCALE_STEP,
  type CameraConfigPatch,
  type CameraState,
  type DetectorSettings,
} from '../types';
import {CommittedRangeSlider} from './CommittedRangeSlider';
import {IconAlertTriangle} from './Icons';

interface DetectionTabProps {
  camera: CameraState;
  disabled: boolean;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<boolean | void>;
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

const PERCENT_SCALE = 100;

/**
 * Builds the detector patch when committing a new Max Single-Tag Ambiguity limit,
 * keeping the warning threshold <= the rejection threshold in the same atomic patch.
 */
export function buildMaxSingleTagAmbiguityPatch(
  nextMaxAmbiguity: number,
  currentWarnThreshold: number,
): Partial<DetectorSettings> {
  const clampedMax = clampMaxSingleTagAmbiguity(nextMaxAmbiguity);
  const clampedWarn = clampHighAmbiguityWarn(currentWarnThreshold);
  if (clampedMax < clampedWarn) {
    return {
      max_single_tag_ambiguity: clampedMax,
      high_ambiguity_warning_threshold: clampHighAmbiguityWarn(clampedMax),
    };
  }
  return {max_single_tag_ambiguity: clampedMax};
}

export const DetectionTab = memo(function DetectionTab({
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
  const rejectSingleTagId = useId();
  const maxSingleTagAmbId = useId();
  const highAmbWarnId = useId();
  const singleTagTrustScaleId = useId();
  const maxTagRangeId = useId();
  const maxReprojErrorId = useId();
  const gpuPipelineId = useId();
  const gpuRoiId = useId();
  const minTagPxId = useId();
  const quadSigmaId = useId();
  const cpuThreadsId = useId();
  const contig3BitId = useId();

  const [busy, setBusy] = useState(false);
  const det = camera.detector;
  const maxSingleTagAmb =
    det.max_single_tag_ambiguity ?? DEFAULT_MAX_SINGLE_TAG_AMBIGUITY;
  const highAmbWarn =
    det.high_ambiguity_warning_threshold ?? DEFAULT_HIGH_AMBIGUITY_WARN;
  const rejectSingleTag = Boolean(det.reject_single_tag_poses);
  const singleTagTrustScale =
    det.single_tag_trust_scale ?? DEFAULT_SINGLE_TAG_TRUST_SCALE;
  const maxTagRangeM = det.max_tag_range_m ?? DEFAULT_MAX_TAG_RANGE_M;
  const maxReprojErrorPx =
    det.max_reproj_error_px ?? DEFAULT_MAX_REPROJ_ERROR_PX;

  async function patchDet(partial: Partial<CameraState['detector']>): Promise<boolean> {
    setBusy(true);
    try {
      const res = await onUpdateConfig({detector: partial});
      return res !== false;
    } catch {
      return false;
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
      <fieldset className="fieldset-box">
        <legend>AprilTag Detector Engine</legend>

        <div className="field-group">
          <div className="field-label-group">
            <span className="field-label-group-lead">
              <label htmlFor={backendId} className="field-label">Compute Backend</label>
              <span
                className="label-help-tip"
                title="Selects whether AprilTag detection runs on the Apple Metal GPU or CPU cores."
                aria-label="Selects whether AprilTag detection runs on the Apple Metal GPU or CPU cores."
              >
                ?
              </span>
            </span>
          </div>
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
          <div className="field-label-group">
            <span className="field-label-group-lead">
              <label htmlFor={familyId} className="field-label">AprilTag Family</label>
              <span
                className="label-help-tip"
                title="Must match official field tags (FRC 2024–2026 uses tag36h11)."
                aria-label="Must match official field tags (FRC 2024–2026 uses tag36h11)."
              >
                ?
              </span>
            </span>
          </div>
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

        <CommittedRangeSlider
          id={decimateId}
          label="Quad Decimation"
          helpTip="1.0x detects farthest tags; higher values run faster by downsampling initial quad search (1.0–8.0x)."
          hint="1.0–8.0x · 1.0x max range"
          min={MIN_QUAD_DECIMATE}
          max={MAX_QUAD_DECIMATE}
          step={QUAD_DECIMATE_STEP}
          value={det.quad_decimate}
          resetKey={camera.stable_key}
          normalize={clampQuadDecimate}
          formatValue={(v) => `${v.toFixed(1)}x`}
          disabled={disabled}
          onCommit={(val) => patchDet({quad_decimate: val})}
        />

        <CommittedRangeSlider
          id={marginId}
          label="Min Decision Margin"
          helpTip="Rejects low-contrast false positives (0–200; typical FRC sweet spot: 20–35)."
          hint="0–200 · typical FRC 20–35"
          min={MIN_DECISION_MARGIN}
          max={MAX_DECISION_MARGIN}
          step={1}
          value={det.min_decision_margin}
          resetKey={camera.stable_key}
          normalize={clampDecisionMargin}
          formatValue={(v) => v.toFixed(0)}
          disabled={disabled}
          onCommit={(val) => patchDet({min_decision_margin: val})}
        />

        <CommittedRangeSlider
          id={hammingId}
          label="Max Hamming Error Bits"
          helpTip="Keep at 0 or 1 to prevent misreading blurry banners as fake AprilTag IDs (0–3 bits)."
          hint="0–3 bits · 0–1 avoids false IDs"
          min={MIN_HAMMING_BITS}
          max={MAX_HAMMING_BITS}
          step={1}
          value={det.max_hamming}
          resetKey={camera.stable_key}
          normalize={clampMaxHamming}
          formatValue={(v) => `${v} bits`}
          disabled={disabled}
          onCommit={(val) => patchDet({max_hamming: val})}
        />
      </fieldset>

      <fieldset className="fieldset-box">
        <legend>Corner &amp; Pose Refinement</legend>

        <div className="stack-sm">
          <label className="check-label" htmlFor={edgeId}>
            <input
              id={edgeId}
              type="checkbox"
              checked={det.refine_edges}
              disabled={disabled || busy}
              onChange={(e) => void patchDet({refine_edges: e.target.checked})}
            />
            <span>Subpixel Edge Refinement</span>
            <span
              className="label-help-tip"
              title="Sharpens tag corner coordinates to sub-pixel accuracy for tighter robot pose estimates."
              aria-label="Sharpens tag corner coordinates to sub-pixel accuracy for tighter robot pose estimates."
            >
              ?
            </span>
          </label>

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
            <span>Photometric Interior (Stage 6.5)</span>
            <span
              className="label-help-tip"
              title="Aligns full tag interior intensity to stabilize distant or slightly motion-blurred tags."
              aria-label="Aligns full tag interior intensity to stabilize distant or slightly motion-blurred tags."
            >
              ?
            </span>
          </label>
        </div>
      </fieldset>

      <fieldset className="fieldset-box">
        <legend>Pose Validation &amp; Single-Tag Trust</legend>

        <div className="stack-sm">
          <label className="check-label" htmlFor={rejectSingleTagId}>
            <input
              id={rejectSingleTagId}
              name="reject_single_tag_poses"
              type="checkbox"
              checked={rejectSingleTag}
              disabled={disabled || busy}
              onChange={(e) =>
                void patchDet({reject_single_tag_poses: e.target.checked})
              }
            />
            <span>Reject Single-Tag Poses</span>
            <span
              className="label-help-tip"
              title="Require 2+ visible AprilTags for pose output; single-tag frames are marked SINGLE-TAG REJECTED."
              aria-label="Require 2+ visible AprilTags for pose output; single-tag frames are marked SINGLE-TAG REJECTED."
            >
              ?
            </span>
          </label>

          <CommittedRangeSlider
            id={maxSingleTagAmbId}
            name="max_single_tag_ambiguity"
            label="Max Single-Tag Ambiguity"
            helpTip={`Maximum single-tag IPPE pose ambiguity ratio accepted before rejecting the pose (${MIN_SINGLE_TAG_AMBIGUITY.toFixed(2)}–${MAX_SINGLE_TAG_AMBIGUITY.toFixed(2)}; default ${DEFAULT_MAX_SINGLE_TAG_AMBIGUITY.toFixed(2)}).`}
            hint={`${MIN_SINGLE_TAG_AMBIGUITY.toFixed(2)}–${MAX_SINGLE_TAG_AMBIGUITY.toFixed(2)} · default ${DEFAULT_MAX_SINGLE_TAG_AMBIGUITY.toFixed(2)}`}
            min={MIN_SINGLE_TAG_AMBIGUITY}
            max={MAX_SINGLE_TAG_AMBIGUITY}
            step={SINGLE_TAG_AMBIGUITY_STEP}
            value={maxSingleTagAmb}
            resetKey={camera.stable_key}
            normalize={clampMaxSingleTagAmbiguity}
            formatValue={(v) => v.toFixed(2)}
            disabled={disabled}
            onCommit={(val) =>
              patchDet(buildMaxSingleTagAmbiguityPatch(val, highAmbWarn))
            }
          />

          <CommittedRangeSlider
            id={highAmbWarnId}
            name="high_ambiguity_warning_threshold"
            label="Ambiguity Warning Threshold"
            helpTip={`IPPE ambiguity ratio above which a high-ambiguity warning is raised before rejection (${MIN_HIGH_AMBIGUITY_WARN.toFixed(2)}–${MAX_HIGH_AMBIGUITY_WARN.toFixed(2)}; default ${DEFAULT_HIGH_AMBIGUITY_WARN.toFixed(2)}).`}
            hint={`${MIN_HIGH_AMBIGUITY_WARN.toFixed(2)}–${MAX_HIGH_AMBIGUITY_WARN.toFixed(2)} · default ${DEFAULT_HIGH_AMBIGUITY_WARN.toFixed(2)}`}
            min={MIN_HIGH_AMBIGUITY_WARN}
            max={MAX_HIGH_AMBIGUITY_WARN}
            step={HIGH_AMBIGUITY_WARN_STEP}
            value={highAmbWarn}
            resetKey={camera.stable_key}
            normalize={clampHighAmbiguityWarn}
            formatValue={(v) => v.toFixed(2)}
            disabled={disabled}
            onCommit={(val) =>
              patchDet({high_ambiguity_warning_threshold: val})
            }
          />

          <CommittedRangeSlider
            id={singleTagTrustScaleId}
            name="single_tag_trust_scale"
            label="Single-Tag Fusion Weight"
            helpTip={`Relative multi-camera fusion weight applied to single-tag poses versus multi-tag cameras (${Math.round(MIN_SINGLE_TAG_TRUST_SCALE * PERCENT_SCALE)}%–${Math.round(MAX_SINGLE_TAG_TRUST_SCALE * PERCENT_SCALE)}%; default ${Math.round(DEFAULT_SINGLE_TAG_TRUST_SCALE * PERCENT_SCALE)}%).`}
            hint={`${Math.round(MIN_SINGLE_TAG_TRUST_SCALE * PERCENT_SCALE)}%–${Math.round(MAX_SINGLE_TAG_TRUST_SCALE * PERCENT_SCALE)}% · default ${Math.round(DEFAULT_SINGLE_TAG_TRUST_SCALE * PERCENT_SCALE)}%`}
            min={MIN_SINGLE_TAG_TRUST_SCALE}
            max={MAX_SINGLE_TAG_TRUST_SCALE}
            step={SINGLE_TAG_TRUST_SCALE_STEP}
            value={singleTagTrustScale}
            resetKey={camera.stable_key}
            normalize={clampSingleTagTrustScale}
            formatValue={(v) => `${Math.round(v * PERCENT_SCALE)}%`}
            disabled={disabled || rejectSingleTag}
            onCommit={(val) => patchDet({single_tag_trust_scale: val})}
          />

          <CommittedRangeSlider
            id={maxTagRangeId}
            name="max_tag_range_m"
            label="Max Tag Range"
            helpTip={`Rejects AprilTags detected farther than this distance from the camera (${MIN_MAX_TAG_RANGE_M.toFixed(1)}–${MAX_MAX_TAG_RANGE_M.toFixed(1)} m; default ${DEFAULT_MAX_TAG_RANGE_M.toFixed(1)} m).`}
            hint={`${MIN_MAX_TAG_RANGE_M.toFixed(1)}–${MAX_MAX_TAG_RANGE_M.toFixed(1)} m · default ${DEFAULT_MAX_TAG_RANGE_M.toFixed(1)} m`}
            min={MIN_MAX_TAG_RANGE_M}
            max={MAX_MAX_TAG_RANGE_M}
            step={MAX_TAG_RANGE_STEP_M}
            value={maxTagRangeM}
            resetKey={camera.stable_key}
            normalize={clampMaxTagRangeM}
            formatValue={(v) => `${v.toFixed(1)} m`}
            disabled={disabled}
            onCommit={(val) => patchDet({max_tag_range_m: val})}
          />

          <CommittedRangeSlider
            id={maxReprojErrorId}
            name="max_reproj_error_px"
            label="Max Reprojection Error"
            helpTip={`Rejects tag poses whose PnP corner reprojection error exceeds this pixel threshold (${MIN_MAX_REPROJ_ERROR_PX.toFixed(1)}–${MAX_MAX_REPROJ_ERROR_PX.toFixed(1)} px; default ${DEFAULT_MAX_REPROJ_ERROR_PX.toFixed(1)} px).`}
            hint={`${MIN_MAX_REPROJ_ERROR_PX.toFixed(1)}–${MAX_MAX_REPROJ_ERROR_PX.toFixed(1)} px · default ${DEFAULT_MAX_REPROJ_ERROR_PX.toFixed(1)} px`}
            min={MIN_MAX_REPROJ_ERROR_PX}
            max={MAX_MAX_REPROJ_ERROR_PX}
            step={MAX_REPROJ_ERROR_STEP_PX}
            value={maxReprojErrorPx}
            resetKey={camera.stable_key}
            normalize={clampMaxReprojErrorPx}
            formatValue={(v) => `${v.toFixed(1)} px`}
            disabled={disabled}
            onCommit={(val) => patchDet({max_reproj_error_px: val})}
          />
        </div>
      </fieldset>

      <details className="panel-disclosure">
        <summary>
          <span>Advanced Detector Settings</span>
        </summary>
        <div className="panel-disclosure-body stack-sm">
          <div className="field-group">
            <div className="field-label-group">
              <span className="field-label-group-lead">
                <label htmlFor={gpuPipelineId} className="field-label">GPU Pipeline Mode</label>
                <span
                  className="label-help-tip"
                  title="Metal GPU quad extraction mode (ignored on CPU backend)."
                  aria-label="Metal GPU quad extraction mode (ignored on CPU backend)."
                >
                  ?
                </span>
              </span>
            </div>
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
            <div className="field-label-group">
              <span className="field-label-group-lead">
                <label htmlFor={gpuRoiId} className="field-label">GPU ROI / Tracking Mode</label>
                <span
                  className="label-help-tip"
                  title="Controls Metal tile filtering and frame-to-frame tag tracking (ignored on CPU backend)."
                  aria-label="Controls Metal tile filtering and frame-to-frame tag tracking (ignored on CPU backend)."
                >
                  ?
                </span>
              </span>
            </div>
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

          <CommittedRangeSlider
            id={minTagPxId}
            name="min_tag_px"
            label="Min Tag Size"
            helpTip={`Rejects tiny distant tag quads smaller than this edge length (${MIN_TAG_SIZE_PX}–${MAX_TAG_SIZE_PX} px).`}
            hint={`${MIN_TAG_SIZE_PX}–${MAX_TAG_SIZE_PX} px min edge`}
            min={MIN_TAG_SIZE_PX}
            max={MAX_TAG_SIZE_PX}
            step={1}
            value={det.min_tag_px}
            resetKey={camera.stable_key}
            normalize={clampMinTagPx}
            formatValue={(v) => `${v} px`}
            disabled={disabled}
            onCommit={(val) => patchDet({min_tag_px: val})}
          />

          <CommittedRangeSlider
            id={quadSigmaId}
            name="quad_sigma"
            label="Gaussian Pre-Blur"
            helpTip={`Gaussian blur sigma before quad segmentation to reduce sensor noise (${MIN_QUAD_SIGMA_PX.toFixed(1)}–${MAX_QUAD_SIGMA_PX.toFixed(1)} px; 0.0 = off).`}
            hint={`${MIN_QUAD_SIGMA_PX.toFixed(1)}–${MAX_QUAD_SIGMA_PX.toFixed(1)} px (0.0 = off)`}
            min={MIN_QUAD_SIGMA_PX}
            max={MAX_QUAD_SIGMA_PX}
            step={QUAD_SIGMA_STEP_PX}
            value={det.quad_sigma}
            resetKey={camera.stable_key}
            normalize={clampQuadSigmaPx}
            formatValue={(v) => `${v.toFixed(1)} px`}
            disabled={disabled}
            onCommit={(val) => patchDet({quad_sigma: val})}
          />

          <CommittedRangeSlider
            id={cpuThreadsId}
            name="cpu_threads"
            label="CPU Worker Threads"
            helpTip={`Worker thread count used by the CPU AprilTag3 backend (${MIN_CPU_THREADS}–${MAX_CPU_THREADS}).`}
            hint={`${MIN_CPU_THREADS}–${MAX_CPU_THREADS} threads (CPU backend)`}
            min={MIN_CPU_THREADS}
            max={MAX_CPU_THREADS}
            step={1}
            value={det.cpu_threads}
            resetKey={camera.stable_key}
            normalize={clampCpuThreads}
            formatValue={(v) => String(v)}
            disabled={disabled}
            onCommit={(val) => patchDet({cpu_threads: val})}
          />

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
            <span>Allow Contiguous 3-Bit Correction</span>
            <span
              className="label-help-tip"
              title="Permits decoding when 3 bit errors are adjacent in the tag grid; disable for stricter false-positive rejection."
              aria-label="Permits decoding when 3 bit errors are adjacent in the tag grid; disable for stricter false-positive rejection."
            >
              ?
            </span>
          </label>
        </div>
      </details>

      {/* Placed below interactive controls so transient ambiguity flicker never shifts inputs */}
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
    </div>
  );
});
