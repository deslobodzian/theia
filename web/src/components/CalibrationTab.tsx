import {useEffect, useId, useRef, useState} from 'react';
import {
  CALIBRATION_CELL_COVERED_SAMPLES,
  CALIBRATION_GRID_CELLS,
  CALIBRATION_GRID_DIM,
  getCameraDisplayRotationDeg,
  GOOD_CALIBRATION_RMS_PX,
  POOR_CALIBRATION_RMS_PX,
  type CalibrationBoardType,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationQuality,
  type CalibrationStartRequest,
  type CameraState,
  type DistortionModel,
  type ImportCalibrationResponse,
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
  IconTrash,
  IconUpload,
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
  onDeleteSample: (sampleId: number) => Promise<void>;
  onExportJson: (
    format: CalibrationIoFormat,
    width?: number,
    height?: number,
  ) => Promise<Record<string, unknown> | null>;
  onImportJson: (
    format: CalibrationImportFormat,
    data: unknown,
  ) => Promise<ImportCalibrationResponse | null>;
}

// Calibration board defaults & input bounds (matches core/calibration_session.hpp & vision_server.cc).
const MIN_BOARD_COLS = 2;
const MAX_BOARD_COLS = 12;
const DEFAULT_BOARD_COLS = 6;
const MIN_BOARD_ROWS = 2;
const MAX_BOARD_ROWS = 12;
const DEFAULT_BOARD_ROWS = 4;
const MIN_CALIBRATION_TAG_SIZE_M = 0.01;
const MAX_CALIBRATION_TAG_SIZE_M = 1.0;
const DEFAULT_CALIBRATION_TAG_SIZE_M = 0.04;
const CALIBRATION_TAG_SIZE_STEP_M = 0.001;
const MIN_TAG_SPACING_RATIO = 0.05;
const MAX_TAG_SPACING_RATIO = 2.0;
const DEFAULT_TAG_SPACING_RATIO = 0.3;
const TAG_SPACING_STEP = 0.05;
const MIN_FIRST_TAG_ID = 0;
const MAX_SOLVER_TAG_ID = 500;
const DEFAULT_FIRST_TAG_ID = 0;
const MM_PER_M = 1000;

// Per-view RMS badge thresholds for visual inspection of individual calibration frames.
const VIEW_RMS_OK_THRESHOLD_PX = 0.5;
const VIEW_RMS_WARN_THRESHOLD_PX = 1.0;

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
  if (!grid || !Array.isArray(grid)) {
    return new Array<number>(CALIBRATION_GRID_CELLS).fill(0);
  }
  const flat = Array.isArray(grid[0])
    ? (grid as number[][]).flat()
    : (grid as number[]);
  const out = new Array<number>(CALIBRATION_GRID_CELLS).fill(0);
  for (let i = 0; i < CALIBRATION_GRID_CELLS; i++) {
    out[i] = Number(flat[i] ?? 0);
  }
  return out;
}

function verdictSeverity(label: CalibrationQuality): 'ok' | 'warn' | 'fault' {
  if (label === 'Good') return 'ok';
  if (label === 'Fair' || label === 'Unknown') return 'warn';
  return 'fault';
}

function formatHeldOutRms(val: number | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) {
    return 'Unavailable';
  }
  return `${val.toFixed(3)} px`;
}

function hasSchurUncertainty(src: {
  max_corner_uncertainty_px?: number;
  fx_uncertainty_px?: number;
  fy_uncertainty_px?: number;
  cx_uncertainty_px?: number;
  cy_uncertainty_px?: number;
}): boolean {
  return (
    (typeof src.max_corner_uncertainty_px === 'number' &&
      Number.isFinite(src.max_corner_uncertainty_px) &&
      src.max_corner_uncertainty_px > 0) ||
    (typeof src.fx_uncertainty_px === 'number' &&
      Number.isFinite(src.fx_uncertainty_px) &&
      src.fx_uncertainty_px > 0) ||
    (typeof src.fy_uncertainty_px === 'number' &&
      Number.isFinite(src.fy_uncertainty_px) &&
      src.fy_uncertainty_px > 0)
  );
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
  onDeleteSample,
  onExportJson,
  onImportJson,
}: CalibrationTabProps) {
  const calTableId = useId();
  const samplesTableId = useId();
  const importFormatId = useId();
  const importFileId = useId();
  const boardTypeId = useId();
  const colsId = useId();
  const rowsId = useId();
  const tagSizeId = useId();
  const spacingId = useId();
  const firstIdInput = useId();
  const distModelId = useId();

  const [busy, setBusy] = useState(false);
  const [deletingSampleId, setDeletingSampleId] = useState<number | null>(null);
  const [importFormat, setImportFormat] = useState<CalibrationImportFormat>('auto');
  const [ioError, setIoError] = useState<string | null>(null);
  const [ioNotice, setIoNotice] = useState<string | null>(null);
  const [confirmOverwriteOpen, setConfirmOverwriteOpen] = useState(false);
  const overwriteDialogRef = useRef<HTMLDialogElement | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);
  const overwriteTitleId = useId();

  const specInit = camera.calibration_session.board_spec;
  const [boardType, setBoardType] = useState<CalibrationBoardType>(
    specInit?.board_type ?? 'aprilgrid',
  );
  const [cols, setCols] = useState(String(specInit?.cols ?? DEFAULT_BOARD_COLS));
  const [rows, setRows] = useState(String(specInit?.rows ?? DEFAULT_BOARD_ROWS));
  const [tagSizeM, setTagSizeM] = useState(
    String(specInit?.tag_size_m ?? DEFAULT_CALIBRATION_TAG_SIZE_M),
  );
  const [spacingRatio, setSpacingRatio] = useState(
    String(specInit?.tag_spacing_ratio ?? DEFAULT_TAG_SPACING_RATIO),
  );
  const [firstTagId, setFirstTagId] = useState(
    String(specInit?.first_tag_id ?? DEFAULT_FIRST_TAG_ID),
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
    setIoError(null);
    setIoNotice(null);
  }, [camera.stable_key]);

  const activeResKey =
    camera.active_calibration_key ||
    `${camera.negotiated_mode.width || camera.requested_mode.width}x${camera.negotiated_mode.height || camera.requested_mode.height}`;
  const calEntries = Object.entries(camera.calibrations ?? {});
  const session = camera.calibration_session;
  const grid = flattenCoverageGrid(session.coverage_grid);
  const rotDeg = getCameraDisplayRotationDeg(camera.extrinsics);

  const parsedCols = Math.max(
    MIN_BOARD_COLS,
    Math.min(MAX_BOARD_COLS, Math.round(Number(cols) || DEFAULT_BOARD_COLS)),
  );
  const parsedRows = Math.max(
    MIN_BOARD_ROWS,
    Math.min(MAX_BOARD_ROWS, Math.round(Number(rows) || DEFAULT_BOARD_ROWS)),
  );
  const parsedTagM = Math.max(
    MIN_CALIBRATION_TAG_SIZE_M,
    Math.min(MAX_CALIBRATION_TAG_SIZE_M, Number(tagSizeM) || DEFAULT_CALIBRATION_TAG_SIZE_M),
  );
  const parsedSpacing = Math.max(
    MIN_TAG_SPACING_RATIO,
    Math.min(MAX_TAG_SPACING_RATIO, Number(spacingRatio) || DEFAULT_TAG_SPACING_RATIO),
  );
  const parsedFirstId = Math.max(
    MIN_FIRST_TAG_ID,
    Math.min(MAX_SOLVER_TAG_ID, Math.round(Number(firstTagId) || DEFAULT_FIRST_TAG_ID)),
  );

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

  async function handleDeleteSample(sampleId: number) {
    if (disabled || busy || deletingSampleId !== null) return;
    setDeletingSampleId(sampleId);
    try {
      await onDeleteSample(sampleId);
    } finally {
      setDeletingSampleId(null);
    }
  }

  async function handleExportCalibration(format: CalibrationIoFormat) {
    if (busy) return;
    setIoError(null);
    setIoNotice(null);
    const targetEntry = existingCalibration ?? calEntries[0]?.[1];
    const targetResKey = existingCalibration
      ? activeResKey
      : (calEntries[0]?.[0] ?? activeResKey);
    setBusy(true);
    try {
      const doc = await onExportJson(
        format,
        targetEntry?.width,
        targetEntry?.height,
      );
      if (!doc) return;
      const blob = new Blob([JSON.stringify(doc, null, 2)], {
        type: 'application/json',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const safeName = camera.name.replace(/[^a-zA-Z0-9_-]+/g, '-').toLowerCase();
      a.href = url;
      a.download = `${safeName}-${targetResKey}-${format}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setIoNotice(`Exported ${format} calibration JSON (${targetResKey}).`);
    } finally {
      setBusy(false);
    }
  }

  async function handleImportCalibrationFile(file: File | null) {
    if (!file || disabled || busy) return;
    setIoError(null);
    setIoNotice(null);
    setBusy(true);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as unknown;
      const res = await onImportJson(importFormat, parsed);
      if (res?.ok) {
        const rmsLabel =
          typeof res.calibration_record.reproj_error_px === 'number' &&
          Number.isFinite(res.calibration_record.reproj_error_px) &&
          res.calibration_record.reproj_error_px >= 0
            ? `${res.calibration_record.reproj_error_px.toFixed(3)} px RMS`
            : 'unknown RMS';
        const warningSuffix =
          res.quality_warning ||
          (res.calibration_record.quality_label === 'Unknown'
            ? 'Warning: RMS error is unknown — verify pose accuracy before competition.'
            : '');
        setIoNotice(
          `Imported ${res.resolution} calibration (${res.calibration_record.distortion_model}, ${rmsLabel}).${warningSuffix ? ` ${warningSuffix}` : ''}`,
        );
      }
    } catch (err) {
      setIoError(
        `Could not parse calibration JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setBusy(false);
    }
  }

  const samples = session.samples ?? [];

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
                  min={MIN_BOARD_COLS}
                  max={MAX_BOARD_COLS}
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
                  min={MIN_BOARD_ROWS}
                  max={MAX_BOARD_ROWS}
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
              min={MIN_FIRST_TAG_ID}
              max={MAX_SOLVER_TAG_ID}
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
              {(parsedTagM * MM_PER_M).toFixed(1)} mm square
            </span>
            <input
              id={tagSizeId}
              type="number"
              min={MIN_CALIBRATION_TAG_SIZE_M}
              max={MAX_CALIBRATION_TAG_SIZE_M}
              step={CALIBRATION_TAG_SIZE_STEP_M}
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
                Gap {(parsedTagM * parsedSpacing * MM_PER_M).toFixed(1)} mm
              </span>
              <input
                id={spacingId}
                type="number"
                min={MIN_TAG_SPACING_RATIO}
                max={MAX_TAG_SPACING_RATIO}
                step={TAG_SPACING_STEP}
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
                This board uses IDs {currentBoardSpec.first_tag_id}–{lastBoardTagId}. Solver sessions still support IDs {MIN_FIRST_TAG_ID}–{MAX_SOLVER_TAG_ID}, but SVG download/print is disabled above ID {MAX_PRINTABLE_TAG_ID} to prevent emitting wrong tag patterns.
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
                  const maxIdx = CALIBRATION_GRID_DIM - 1;
                  const dr = Math.floor(idx / CALIBRATION_GRID_DIM);
                  const dc = idx % CALIBRATION_GRID_DIM;
                  let sr = dr;
                  let sc = dc;
                  if (rotDeg === 90) {
                    sr = maxIdx - dc;
                    sc = dr;
                  } else if (rotDeg === 180) {
                    sr = maxIdx - dr;
                    sc = maxIdx - dc;
                  } else if (rotDeg === 270) {
                    sr = dc;
                    sc = maxIdx - dr;
                  }
                  const count = grid[sr * CALIBRATION_GRID_DIM + sc] ?? 0;
                  const cls =
                    count >= CALIBRATION_CELL_COVERED_SAMPLES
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

        {/* Per-Snapshot Calibration Samples Table */}
        {(session.active || samples.length > 0) && (
          <div className="stack-sm">
            <h3 id={samplesTableId} className="section-subheading">
              Captured Snapshots ({samples.length})
            </h3>
            <div
              tabIndex={0}
              role="region"
              aria-labelledby={samplesTableId}
              className="table-wrapper"
            >
              <table className="data-table data-table-responsive">
                <caption className="visually-hidden">
                  Captured calibration board snapshots for {camera.name}
                </caption>
                <thead>
                  <tr>
                    <th scope="col">ID</th>
                    <th scope="col">Cell (r, c)</th>
                    <th scope="col">Scale</th>
                    <th scope="col">Tilt</th>
                    <th scope="col">Reproj (px)</th>
                    <th scope="col">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {samples.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="text-muted">
                        No snapshots captured yet.
                      </td>
                    </tr>
                  ) : (
                    samples.map((s) => (
                      <tr key={s.id}>
                        <th scope="row">#{s.id}</th>
                        <td data-label="Cell (r, c)" className="mono">
                          ({s.cell_row}, {s.cell_col})
                        </td>
                        <td data-label="Scale" className="mono">
                          {s.scale_bucket}
                        </td>
                        <td data-label="Tilt">
                          <StatusBadge
                            severity={s.skewed ? 'ok' : 'neutral'}
                            label={s.skewed ? 'Skewed' : 'Flat'}
                          />
                        </td>
                        <td data-label="Reproj (px)" className="mono">
                          {typeof s.reproj_error_px === 'number' &&
                          Number.isFinite(s.reproj_error_px) &&
                          s.reproj_error_px >= 0
                            ? `${s.reproj_error_px.toFixed(3)} px`
                            : 'Pending'}
                        </td>
                        <td data-label="Action">
                          <button
                            type="button"
                            className="btn btn-compact btn-danger"
                            aria-label={`Delete sample #${s.id}`}
                            disabled={disabled || busy || deletingSampleId !== null}
                            onClick={() => void handleDeleteSample(s.id)}
                          >
                            <IconTrash size={14} />
                            <span>
                              {deletingSampleId === s.id ? 'Deleting…' : 'Delete'}
                            </span>
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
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
                <table className="readback-table" style={{marginBlock: '6px'}}>
                  <tbody>
                    <tr>
                      <th scope="row">Training RMS</th>
                      <td className="mono">{session.last_reproj_error_px.toFixed(3)} px</td>
                      <th scope="row">Held-Out CV RMS</th>
                      <td className="mono">{formatHeldOutRms(session.held_out_reproj_error_px)}</td>
                    </tr>
                    <tr>
                      <th scope="row">Max Corner Unc.</th>
                      <td className="mono">
                        {hasSchurUncertainty(session) &&
                        typeof session.max_corner_uncertainty_px === 'number'
                          ? `±${session.max_corner_uncertainty_px.toFixed(3)} px`
                          : '—'}
                      </td>
                      <th scope="row">Schur Intrinsics (±px)</th>
                      <td className="mono">
                        {hasSchurUncertainty(session)
                          ? `fx ±${(session.fx_uncertainty_px ?? 0).toFixed(2)} · fy ±${(session.fy_uncertainty_px ?? 0).toFixed(2)} · cx ±${(session.cx_uncertainty_px ?? 0).toFixed(2)} · cy ±${(session.cy_uncertainty_px ?? 0).toFixed(2)}`
                          : '—'}
                      </td>
                    </tr>
                  </tbody>
                </table>
                {applyRejected && (
                  <p className="alert-detail">
                    <strong>Calibration NOT applied:</strong>{' '}
                    {session.apply_rejected_reason ||
                      'Solve quality or board diversity failed the safety gate; previous active calibration remains unchanged.'}
                  </p>
                )}
                <p className="alert-detail">
                  {applyRejected
                    ? `Re-run calibration with a multi-tag AprilGrid covering all ${CALIBRATION_GRID_CELLS} zones and varied tilt before using this camera for pose.`
                    : session.last_quality_label === 'Good'
                      ? `Reprojection error < ${GOOD_CALIBRATION_RMS_PX.toFixed(2)} px. Click Save to Mac mini above so this calibration persists across power cycles.`
                      : session.last_quality_label === 'Fair'
                        ? `Reprojection error ${GOOD_CALIBRATION_RMS_PX.toFixed(2)}–${POOR_CALIBRATION_RMS_PX.toFixed(2)} px. Usable, or re-run with steadier AprilGrid captures near image corners.`
                        : `Reprojection error >= ${POOR_CALIBRATION_RMS_PX.toFixed(2)} px. Check printed board scale (100% size), lighting, and cover all ${CALIBRATION_GRID_CELLS} zones before a match.`}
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
                            errPx < VIEW_RMS_OK_THRESHOLD_PX
                              ? 'badge-ok'
                              : errPx < VIEW_RMS_WARN_THRESHOLD_PX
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

      {/* Saved Calibrations Table + OpenCV / PhotonVision JSON Import/Export */}
      <div className="stack-sm">
        <div className="row-between">
          <h3 id={calTableId} className="section-subheading">
            Saved Calibrations for {camera.name}
          </h3>
          <div className="row-wrap">
            <button
              type="button"
              className="btn btn-compact"
              disabled={busy || calEntries.length === 0}
              onClick={() => void handleExportCalibration('opencv')}
            >
              <IconDownload size={14} />
              <span>Export OpenCV JSON</span>
            </button>
            <button
              type="button"
              className="btn btn-compact"
              disabled={busy || calEntries.length === 0}
              onClick={() => void handleExportCalibration('photonvision')}
            >
              <IconDownload size={14} />
              <span>Export PhotonVision JSON</span>
            </button>
          </div>
        </div>

        <div className="row-wrap">
          <label htmlFor={importFormatId} className="field-label" style={{fontSize: '0.78rem'}}>
            Import Format
          </label>
          <select
            id={importFormatId}
            className="field-select"
            style={{inlineSize: 'auto', minBlockSize: '44px'}}
            value={importFormat}
            disabled={disabled || busy}
            onChange={(e) => setImportFormat(e.target.value as CalibrationImportFormat)}
          >
            <option value="auto">Auto-detect</option>
            <option value="opencv">OpenCV JSON</option>
            <option value="photonvision">PhotonVision JSON</option>
          </select>
          <input
            ref={importInputRef}
            id={importFileId}
            type="file"
            accept=".json,application/json"
            className="visually-hidden"
            disabled={disabled || busy}
            onChange={(e) => {
              const file = e.target.files?.[0] ?? null;
              e.target.value = '';
              void handleImportCalibrationFile(file);
            }}
          />
          <button
            type="button"
            className="btn btn-compact"
            disabled={disabled || busy}
            onClick={() => importInputRef.current?.click()}
          >
            <IconUpload size={14} />
            <span>Import OpenCV / PhotonVision JSON</span>
          </button>
        </div>

        {ioError && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconAlertTriangle size={16} />
            </span>
            <p className="alert-detail">{ioError}</p>
          </div>
        )}
        {ioNotice && (
          <div className="alert-banner alert-banner-ok" role="status">
            <span className="alert-icon">
              <IconCheckCircle size={16} />
            </span>
            <p className="alert-detail">{ioNotice}</p>
          </div>
        )}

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
                <th scope="col">Train / CV RMS</th>
                <th scope="col">Schur Unc.</th>
                <th scope="col">Verdict</th>
                <th scope="col">fx / fy (px)</th>
              </tr>
            </thead>
            <tbody>
              {calEntries.length === 0 ? (
                <tr>
                  <td colSpan={5} className="text-muted">
                    No lens calibrations saved for this camera yet.
                  </td>
                </tr>
              ) : (
                calEntries.map(([resKey, entry]) => {
                  const isActive = resKey === activeResKey;
                  const heldOutStr =
                    typeof entry.held_out_reproj_error_px === 'number' &&
                    Number.isFinite(entry.held_out_reproj_error_px) &&
                    entry.held_out_reproj_error_px >= 0
                      ? `${entry.held_out_reproj_error_px.toFixed(3)} px`
                      : '—';
                  const hasUnc = hasSchurUncertainty(entry);
                  return (
                    <tr key={resKey} className={isActive ? 'row-active' : undefined}>
                      <th scope="row">
                        {resKey}
                        {isActive && ' (Active)'}
                      </th>
                      <td data-label="Train / CV RMS" className="mono">
                        {typeof entry.reproj_error_px === 'number' &&
                        Number.isFinite(entry.reproj_error_px) &&
                        entry.reproj_error_px >= 0
                          ? `${entry.reproj_error_px.toFixed(3)} px`
                          : 'unknown'}{' '}
                        / {heldOutStr}
                      </td>
                      <td
                        data-label="Schur Unc."
                        className="mono"
                        title={
                          hasUnc
                            ? `Max corner ±${(entry.max_corner_uncertainty_px ?? 0).toFixed(3)} px · fx ±${(entry.fx_uncertainty_px ?? 0).toFixed(2)} px, fy ±${(entry.fy_uncertainty_px ?? 0).toFixed(2)} px, cx ±${(entry.cx_uncertainty_px ?? 0).toFixed(2)} px, cy ±${(entry.cy_uncertainty_px ?? 0).toFixed(2)} px`
                            : 'Schur uncertainty unavailable'
                        }
                      >
                        {hasUnc && typeof entry.max_corner_uncertainty_px === 'number' ? (
                          <div>
                            <div>±{entry.max_corner_uncertainty_px.toFixed(3)} px</div>
                            <div className="metric-sub">
                              f±{(entry.fx_uncertainty_px ?? 0).toFixed(2)}/{(entry.fy_uncertainty_px ?? 0).toFixed(2)} · c±{(entry.cx_uncertainty_px ?? 0).toFixed(2)}/{(entry.cy_uncertainty_px ?? 0).toFixed(2)}
                            </div>
                          </div>
                        ) : (
                          '—'
                        )}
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
              ? typeof existingCalibration.reproj_error_px === 'number' &&
                Number.isFinite(existingCalibration.reproj_error_px) &&
                existingCalibration.reproj_error_px >= 0
                ? `${existingCalibration.reproj_error_px.toFixed(3)} px RMS`
                : 'unknown RMS'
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
