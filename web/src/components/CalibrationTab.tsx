import {useEffect, useId, useRef, useState} from 'react';
import {
  getCameraDisplayRotationDeg,
  type CalibrationBoardType,
  type CalibrationQuality,
  type CalibrationStartRequest,
  type CameraState,
  type DistortionModel,
} from '../types';
import {
  downloadAprilGridSvg,
  MAX_PRINTABLE_TAG_ID,
  printAprilGridSvg,
} from './aprilGridSvg';
import {StatusBadge, UnsavedChangesBanner} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconCheckCircle,
  IconCrosshair,
  IconDownload,
  IconPrinter,
} from './Icons';

interface CalibrationTabProps {
  camera: CameraState;
  disabled: boolean;
  unsavedChanges: boolean;
  saving: boolean;
  onSaveConfig: () => Promise<void>;
  onStart: (opts: CalibrationStartRequest) => Promise<void>;
  onCapture: () => Promise<void>;
  onSolve: () => Promise<void>;
  onCancel: () => Promise<void>;
}

const CELL_LABELS = [
  'Top-L',
  'Top-C',
  'Top-R',
  'Mid-L',
  'Center',
  'Mid-R',
  'Bot-L',
  'Bot-C',
  'Bot-R',
];

function flattenCoverageGrid(grid: number[] | number[][] | undefined): number[] {
  if (!grid || !Array.isArray(grid)) return [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const flat = Array.isArray(grid[0])
    ? (grid as number[][]).flat()
    : (grid as number[]);
  const out = new Array<number>(9).fill(0);
  for (let i = 0; i < 9; i++) {
    out[i] = Number(flat[i] ?? 0);
  }
  return out;
}

function verdictSeverity(label: CalibrationQuality): 'ok' | 'warn' | 'fault' {
  if (label === 'Good') return 'ok';
  if (label === 'Fair') return 'warn';
  return 'fault';
}

export function CalibrationTab({
  camera,
  disabled,
  unsavedChanges,
  saving,
  onSaveConfig,
  onStart,
  onCapture,
  onSolve,
  onCancel,
}: CalibrationTabProps) {
  const calTableId = useId();
  const boardTypeId = useId();
  const colsId = useId();
  const rowsId = useId();
  const tagSizeId = useId();
  const spacingId = useId();
  const firstIdInput = useId();
  const distModelId = useId();

  const [busy, setBusy] = useState(false);
  const [confirmOverwriteOpen, setConfirmOverwriteOpen] = useState(false);
  const overwriteDialogRef = useRef<HTMLDialogElement | null>(null);
  const overwriteTitleId = useId();

  const specInit = camera.calibration_session.board_spec;
  const [boardType, setBoardType] = useState<CalibrationBoardType>(
    specInit?.board_type ?? 'aprilgrid',
  );
  const [cols, setCols] = useState(String(specInit?.cols ?? 6));
  const [rows, setRows] = useState(String(specInit?.rows ?? 4));
  const [tagSizeM, setTagSizeM] = useState(
    String(specInit?.tag_size_m ?? 0.04),
  );
  const [spacingRatio, setSpacingRatio] = useState(
    String(specInit?.tag_spacing_ratio ?? 0.3),
  );
  const [firstTagId, setFirstTagId] = useState(
    String(specInit?.first_tag_id ?? 0),
  );
  const [distortionModel, setDistortionModel] = useState<DistortionModel>(
    camera.calibration_session.distortion_model ?? 'brown_conrady',
  );

  useEffect(() => {
    const bs = camera.calibration_session.board_spec;
    if (bs) {
      setBoardType(bs.board_type);
      setCols(String(bs.cols));
      setRows(String(bs.rows));
      setTagSizeM(String(bs.tag_size_m));
      setSpacingRatio(String(bs.tag_spacing_ratio));
      setFirstTagId(String(bs.first_tag_id));
    }
    if (camera.calibration_session.distortion_model) {
      setDistortionModel(camera.calibration_session.distortion_model);
    }
  }, [camera.stable_key]);

  const activeResKey =
    camera.active_calibration_key ||
    `${camera.negotiated_mode.width || camera.requested_mode.width}x${camera.negotiated_mode.height || camera.requested_mode.height}`;
  const calEntries = Object.entries(camera.calibrations ?? {});
  const session = camera.calibration_session;
  const grid = flattenCoverageGrid(session.coverage_grid);
  const rotDeg = getCameraDisplayRotationDeg(camera.extrinsics);

  const parsedCols = Math.max(2, Math.min(12, Math.round(Number(cols) || 6)));
  const parsedRows = Math.max(2, Math.min(12, Math.round(Number(rows) || 4)));
  const parsedTagM = Math.max(0.01, Math.min(1.0, Number(tagSizeM) || 0.04));
  const parsedSpacing = Math.max(0.05, Math.min(2.0, Number(spacingRatio) || 0.3));
  const parsedFirstId = Math.max(0, Math.min(500, Math.round(Number(firstTagId) || 0)));

  const currentBoardSpec = {
    board_type: boardType,
    cols: boardType === 'single_tag' ? 1 : parsedCols,
    rows: boardType === 'single_tag' ? 1 : parsedRows,
    tag_size_m: parsedTagM,
    tag_spacing_ratio: boardType === 'single_tag' ? 0 : parsedSpacing,
    first_tag_id: parsedFirstId,
  };
  const lastBoardTagId =
    currentBoardSpec.first_tag_id +
    currentBoardSpec.cols * currentBoardSpec.rows -
    1;
  const svgOutOfRange =
    currentBoardSpec.first_tag_id < 0 || lastBoardTagId > MAX_PRINTABLE_TAG_ID;
  const existingCalibration = camera.calibrations?.[activeResKey];

  useEffect(() => {
    const dlg = overwriteDialogRef.current;
    if (!dlg) return;
    if (confirmOverwriteOpen && !dlg.open) {
      dlg.showModal();
    } else if (!confirmOverwriteOpen && dlg.open) {
      dlg.close();
    }
  }, [confirmOverwriteOpen]);

  useEffect(() => {
    const dlg = overwriteDialogRef.current;
    if (!dlg) return;
    const handleClose = () => {
      dlg.returnValue = '';
      setConfirmOverwriteOpen(false);
    };
    dlg.addEventListener('close', handleClose);
    return () => dlg.removeEventListener('close', handleClose);
  }, []);

  async function runAction(fn: () => Promise<void>) {
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  }

  const liveDetected = Boolean(session.live_board_detected);
  const liveTags = session.live_matched_tags ?? 0;
  const liveCorners = session.live_matched_corners ?? 0;

  const boardConfigFieldset = (
    <fieldset className="fieldset-box">
      <legend>Calibration Target Board (AprilGrid tag36h11)</legend>
      <p className="field-hint">
        Use a flat, rigid <strong>AprilGrid (tag36h11)</strong> board for accurate wide-angle lens distortion modeling (Brown-Conrady / Fisheye). Measure the black border square width after printing!
      </p>

        <div className="grid-2">
          <div className="field-group">
            <label htmlFor={boardTypeId} className="field-label">
              Target Type
            </label>
            <select
              id={boardTypeId}
              className="field-select"
              value={boardType}
              disabled={disabled || busy || session.active}
              onChange={(e) =>
                setBoardType(e.target.value as CalibrationBoardType)
              }
            >
              <option value="aprilgrid">AprilGrid (Recommended)</option>
              <option value="single_tag">Single Tag (Fallback)</option>
            </select>
          </div>

          <div className="field-group">
            <label htmlFor={distModelId} className="field-label">
              Lens Distortion Model
            </label>
            <select
              id={distModelId}
              className="field-select"
              value={distortionModel}
              disabled={disabled || busy || session.active}
              onChange={(e) =>
                setDistortionModel(e.target.value as DistortionModel)
              }
            >
              <option value="brown_conrady">Brown-Conrady (Standard / OV9281)</option>
              <option value="kannala_brandt">Kannala-Brandt (Wide Fisheye)</option>
              <option value="pinhole">Pinhole (Zero Distortion)</option>
            </select>
          </div>
        </div>

        <div className="grid-3">
          {boardType === 'aprilgrid' && (
            <>
              <div className="field-group">
                <label htmlFor={colsId} className="field-label">
                  Cols
                </label>
                <input
                  id={colsId}
                  type="number"
                  min={2}
                  max={12}
                  step={1}
                  className="field-input field-input-mono"
                  value={cols}
                  disabled={disabled || busy || session.active}
                  onChange={(e) => setCols(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label htmlFor={rowsId} className="field-label">
                  Rows
                </label>
                <input
                  id={rowsId}
                  type="number"
                  min={2}
                  max={12}
                  step={1}
                  className="field-input field-input-mono"
                  value={rows}
                  disabled={disabled || busy || session.active}
                  onChange={(e) => setRows(e.target.value)}
                />
              </div>
            </>
          )}

          <div className="field-group">
            <label htmlFor={firstIdInput} className="field-label">
              First Tag ID
            </label>
            <input
              id={firstIdInput}
              type="number"
              min={0}
              max={500}
              step={1}
              className="field-input field-input-mono"
              value={firstTagId}
              disabled={disabled || busy || session.active}
              onChange={(e) => setFirstTagId(e.target.value)}
            />
          </div>

          <div className="field-group">
            <label htmlFor={tagSizeId} className="field-label">
              Tag Size (m)
            </label>
            <span className="field-hint mono">
              {(parsedTagM * 1000).toFixed(1)} mm square
            </span>
            <input
              id={tagSizeId}
              type="number"
              min={0.01}
              max={1.0}
              step={0.001}
              className="field-input field-input-mono"
              value={tagSizeM}
              disabled={disabled || busy || session.active}
              onChange={(e) => setTagSizeM(e.target.value)}
            />
          </div>

          {boardType === 'aprilgrid' && (
            <div className="field-group">
              <label htmlFor={spacingId} className="field-label">
                Spacing Ratio
              </label>
              <span className="field-hint mono">
                Gap {(parsedTagM * parsedSpacing * 1000).toFixed(1)} mm
              </span>
              <input
                id={spacingId}
                type="number"
                min={0.05}
                max={2.0}
                step={0.05}
                className="field-input field-input-mono"
                value={spacingRatio}
                disabled={disabled || busy || session.active}
                onChange={(e) => setSpacingRatio(e.target.value)}
              />
            </div>
          )}
        </div>

        {svgOutOfRange && (
          <div className="alert-banner alert-banner-warn" role="status">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">
                Printable SVG Limited to tag36h11 IDs 0–{MAX_PRINTABLE_TAG_ID}
              </span>
              <p className="alert-detail">
                This board uses IDs {currentBoardSpec.first_tag_id}–{lastBoardTagId}. Solver sessions still support IDs 0–500, but SVG download/print is disabled above ID {MAX_PRINTABLE_TAG_ID} to prevent emitting wrong tag patterns.
              </p>
            </div>
          </div>
        )}

        <div className="row-wrap">
          <button
            type="button"
            className="btn btn-compact"
            disabled={svgOutOfRange}
            onClick={() => downloadAprilGridSvg(currentBoardSpec)}
          >
            <IconDownload size={15} />
            <span>Download AprilGrid SVG Target</span>
          </button>
          <button
            type="button"
            className="btn btn-compact"
            disabled={svgOutOfRange}
            onClick={() => printAprilGridSvg(currentBoardSpec)}
          >
            <IconPrinter size={15} />
            <span>Print Target (100% Scale)</span>
          </button>
        </div>
      </fieldset>
  );

  const sessionFieldset = (
    <fieldset className="fieldset-box">
      <legend>Guided Step-by-Step Lens Calibration</legend>
        <p className="field-hint">
          Hold your printed AprilGrid target in front of <strong>{camera.name}</strong> and fill all 9 image zones at near, mid, and far distances with 25–35 deg board tilt.
        </p>

        {session.error && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">Calibration Error</span>
              <p className="alert-detail">{session.error}</p>
            </div>
          </div>
        )}

        {session.active ? (
          <div className="stack-md">
            <div className="row-between">
              <StatusBadge
                severity={session.ready_to_solve ? 'ok' : 'primary'}
                label={`Calibrating ${session.resolution_key || activeResKey}`}
              />
              <span className="mono">
                <strong>{session.samples_captured}</strong> / {session.min_samples} samples
              </span>
            </div>

            {/* Real-time live board detection feedback right above Capture */}
            <div
              className={`alert-banner ${
                liveDetected ? 'alert-banner-ok' : 'alert-banner-warn'
              }`}
              role="status"
              aria-live="polite"
            >
              <span className="alert-icon">
                {liveDetected ? (
                  <IconCheckCircle size={18} />
                ) : (
                  <IconAlertTriangle size={18} />
                )}
              </span>
              <div className="alert-body">
                <span className="alert-title">
                  {liveDetected
                    ? `Board detected: ${liveTags} ${liveTags === 1 ? 'tag' : 'tags'} / ${liveCorners} corners`
                    : 'No calibration board in view'}
                </span>
                <p className="alert-detail">
                  {liveDetected
                    ? 'Hold the target steady and click Capture Sample.'
                    : `Show AprilGrid tag36h11 IDs ${currentBoardSpec.first_tag_id}–${
                        currentBoardSpec.first_tag_id +
                        currentBoardSpec.cols * currentBoardSpec.rows -
                        1
                      } clearly inside the frame.`}
                </p>
              </div>
            </div>

            <div className="cal-instruction-box" role="status" aria-live="polite">
              <div className="row-wrap">
                <IconCrosshair size={18} />
                <span>
                  Next step:{' '}
                  {session.guidance ||
                    'Move AprilGrid board to an uncovered zone and click Capture Sample.'}
                </span>
              </div>
            </div>

            {/* Live 3x3 spatial coverage grid */}
            <div className="stack-sm">
              <span className="section-subheading">3x3 Frame Coverage Grid</span>
              <div
                className="cal-grid-3x3"
                role="group"
                aria-label="3 by 3 calibration board coverage grid"
              >
                {grid.map((_, idx) => {
                  const dr = Math.floor(idx / 3);
                  const dc = idx % 3;
                  let sr = dr;
                  let sc = dc;
                  if (rotDeg === 90) {
                    sr = 2 - dc;
                    sc = dr;
                  } else if (rotDeg === 180) {
                    sr = 2 - dr;
                    sc = 2 - dc;
                  } else if (rotDeg === 270) {
                    sr = dc;
                    sc = 2 - dr;
                  }
                  const count = grid[sr * 3 + sc] ?? 0;
                  const cls =
                    count >= 2
                      ? 'cal-cell cal-cell-covered'
                      : count === 1
                        ? 'cal-cell cal-cell-partial'
                        : 'cal-cell';
                  return (
                    <div key={idx} className={cls}>
                      <span className="cal-cell-count">{count}</span>
                      <span className="cal-cell-tag">{CELL_LABELS[idx]}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Scale & Tilt Diversity Badges */}
            <div className="row-wrap">
              <StatusBadge
                severity={session.scale_buckets.near > 0 ? 'ok' : 'neutral'}
                label={`Near: ${session.scale_buckets.near}`}
              />
              <StatusBadge
                severity={session.scale_buckets.mid > 0 ? 'ok' : 'neutral'}
                label={`Mid: ${session.scale_buckets.mid}`}
              />
              <StatusBadge
                severity={session.scale_buckets.far > 0 ? 'ok' : 'neutral'}
                label={`Far: ${session.scale_buckets.far}`}
              />
              <StatusBadge
                severity={session.skew_diversity_ok ? 'ok' : 'warn'}
                label={
                  session.skew_diversity_ok
                    ? 'Tilt Diversity: OK'
                    : 'Tilt Diversity: Need Tilts'
                }
              />
            </div>

            <div className="row-wrap">
              <button
                type="button"
                className="btn btn-primary"
                disabled={disabled || busy}
                onClick={() => void runAction(onCapture)}
              >
                Capture Sample
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={disabled || busy || !session.ready_to_solve}
                onClick={() => {
                  if (existingCalibration) {
                    setConfirmOverwriteOpen(true);
                  } else {
                    void runAction(onSolve);
                  }
                }}
              >
                Solve Calibration
              </button>
              <button
                type="button"
                className="btn"
                disabled={disabled || busy}
                onClick={() => void runAction(onCancel)}
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <div className="stack-sm">
            <div className="row-wrap">
              <button
                type="button"
                className="btn btn-primary"
                disabled={disabled || busy}
                onClick={() =>
                  void runAction(() =>
                    onStart({
                      ...currentBoardSpec,
                      distortion_model: distortionModel,
                    }),
                  )
                }
              >
                <IconCrosshair size={16} />
                <span>Start Calibration ({activeResKey})</span>
              </button>
            </div>
          </div>
        )}

        {/* Post-solve Verdict Card */}
        {session.last_reproj_error_px !== null && session.last_quality_label && (() => {
          const applyRejected = session.applied_to_config === false;
          const isFault =
            applyRejected || session.last_quality_label === 'Poor';
          const bannerClass = isFault
            ? 'alert-banner-fault'
            : session.last_quality_label === 'Fair'
              ? 'alert-banner-warn'
              : 'alert-banner-ok';
          return (
            <div className={`alert-banner ${bannerClass}`} role={isFault ? 'alert' : 'status'}>
              <span className="alert-icon">
                {!applyRejected && session.last_quality_label === 'Good' ? (
                  <IconCheckCircle size={18} />
                ) : (
                  <IconAlertTriangle size={18} />
                )}
              </span>
              <div className="alert-body">
                <span className="alert-title">
                  Last Solve Result: {session.last_reproj_error_px.toFixed(3)} px —{' '}
                  {session.last_quality_label.toUpperCase()}
                  {applyRejected ? ' (NOT APPLIED TO ACTIVE CONFIG)' : ''}
                </span>
                {applyRejected && (
                  <p className="alert-detail">
                    <strong>Calibration NOT applied:</strong>{' '}
                    {session.apply_rejected_reason ||
                      'Solve quality or board diversity failed the safety gate; previous active calibration remains unchanged.'}
                  </p>
                )}
                <p className="alert-detail">
                  {applyRejected
                    ? 'Re-run calibration with a multi-tag AprilGrid covering all 9 zones and varied tilt before using this camera for pose.'
                    : session.last_quality_label === 'Good'
                      ? 'Reprojection error < 0.35 px. Click Save to Mac mini above so this calibration persists across power cycles.'
                      : session.last_quality_label === 'Fair'
                        ? 'Reprojection error 0.35–0.80 px. Usable, or re-run with steadier AprilGrid captures near image corners.'
                        : 'Reprojection error >= 0.80 px. Check printed board scale (100% size), lighting, and cover all 9 zones before a match.'}
                </p>
                {session.per_view_errors_px && session.per_view_errors_px.length > 0 && (
                  <div className="stack-sm" style={{marginBlockStart: '6px'}}>
                    <span className="section-subheading">
                      Per-View RMS Residuals ({session.per_view_errors_px.length} views)
                    </span>
                    <div className="row-wrap" style={{gap: '4px'}}>
                      {session.per_view_errors_px.map((errPx, idx) => (
                        <span
                          key={idx}
                          className={`badge ${
                            errPx < 0.5
                              ? 'badge-ok'
                              : errPx < 1.0
                                ? 'badge-warn'
                                : 'badge-fault'
                          } mono`}
                        >
                          #{idx + 1}: {errPx.toFixed(2)} px
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })()}

        {session.applied_to_config === false &&
          (session.last_reproj_error_px === null || !session.last_quality_label) && (
            <div className="alert-banner alert-banner-fault" role="alert">
              <span className="alert-icon">
                <IconAlertTriangle size={18} />
              </span>
              <div className="alert-body">
                <span className="alert-title">
                  Calibration NOT Applied to Active Config
                </span>
                <p className="alert-detail">
                  {session.apply_rejected_reason ||
                    'Solve quality or single-tag constraints prevented applying this calibration. Active camera configuration was left unchanged.'}
                </p>
              </div>
            </div>
          )}
      </fieldset>
  );

  return (
    <div className="tabpanel-inner">
      {/* Inline Save CTA when solved calibration or config changes sit in RAM */}
      <UnsavedChangesBanner
        unsaved={unsavedChanges}
        disabled={disabled}
        saving={saving}
        onSave={onSaveConfig}
        context="New calibrations and camera settings are active in RAM — click Save to Mac mini so they survive a robot reboot."
      />

      {/* Missing calibration warning for active resolution */}
      {!camera.calibrated_for_resolution && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <span className="alert-icon">
            <IconAlertTriangle size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              Active resolution {activeResKey} has NO lens calibration
            </span>
            <p className="alert-detail">
              Pose estimates are disabled until you calibrate {camera.name} at {activeResKey} below or switch back to an already-calibrated resolution.
            </p>
          </div>
        </div>
      )}

      {/* Prioritize active calibration capture & live board feedback at the top while calibrating */}
      {session.active ? (
        <>
          {sessionFieldset}
          {boardConfigFieldset}
        </>
      ) : (
        <>
          {boardConfigFieldset}
          {sessionFieldset}
        </>
      )}

      {/* Saved Calibrations Table */}
      <div className="stack-sm">
        <h3 id={calTableId} className="section-subheading">
          Saved Calibrations for {camera.name}
        </h3>
        <div
          tabIndex={0}
          role="region"
          aria-labelledby={calTableId}
          className="table-wrapper"
        >
          <table className="data-table data-table-responsive">
            <caption className="visually-hidden">
              Per-resolution lens calibrations stored for camera {camera.name}
            </caption>
            <thead>
              <tr>
                <th scope="col">Resolution</th>
                <th scope="col">Error (px)</th>
                <th scope="col">Verdict</th>
                <th scope="col">fx / fy (px)</th>
              </tr>
            </thead>
            <tbody>
              {calEntries.length === 0 ? (
                <tr>
                  <td colSpan={4} className="text-muted">
                    No lens calibrations saved for this camera yet.
                  </td>
                </tr>
              ) : (
                calEntries.map(([resKey, entry]) => {
                  const isActive = resKey === activeResKey;
                  return (
                    <tr key={resKey} className={isActive ? 'row-active' : undefined}>
                      <th scope="row">
                        {resKey}
                        {isActive && ' (Active)'}
                      </th>
                      <td data-label="Error" className="mono">
                        {entry.reproj_error_px.toFixed(3)} px
                      </td>
                      <td data-label="Verdict">
                        <StatusBadge
                          severity={verdictSeverity(entry.quality_label)}
                          label={entry.quality_label.toUpperCase()}
                        />
                      </td>
                      <td data-label="fx / fy" className="mono">
                        {entry.fx.toFixed(1)} / {entry.fy.toFixed(1)}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      <dialog
        ref={overwriteDialogRef}
        className="modal-dialog"
        aria-labelledby={overwriteTitleId}
      >
        <div className="modal-header">
          <h1 id={overwriteTitleId} className="row-wrap">
            <IconAlertTriangle size={18} />
            <span>Overwrite Existing Calibration?</span>
          </h1>
        </div>
        <div className="modal-body">
          <p className="alert-detail">
            Camera <strong>{camera.name}</strong> already has a saved{' '}
            <strong>{existingCalibration?.quality_label ?? ''}</strong> calibration for{' '}
            <code>{activeResKey}</code> (
            {existingCalibration
              ? `${existingCalibration.reproj_error_px.toFixed(3)} px RMS`
              : ''}
            ). Solving will replace it in RAM.
          </p>
        </div>
        <div className="modal-footer">
          <button
            type="button"
            className="btn"
            autoFocus
            onClick={() => setConfirmOverwriteOpen(false)}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-danger"
            disabled={disabled || busy}
            onClick={() => {
              setConfirmOverwriteOpen(false);
              void runAction(onSolve);
            }}
          >
            Overwrite &amp; Solve
          </button>
        </div>
      </dialog>
    </div>
  );
}
