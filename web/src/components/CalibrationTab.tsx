import {memo, useEffect, useId, useRef, useState} from 'react';
import {
  CALIBRATION_CELL_COVERED_SAMPLES,
  CALIBRATION_GRID_CELLS,
  CALIBRATION_GRID_DIM,
  DEFAULT_CHARUCO_COLS,
  DEFAULT_CHARUCO_MARKER_SIZE_M,
  DEFAULT_CHARUCO_ROWS,
  DEFAULT_CHARUCO_SQUARE_SIZE_M,
  DEFAULT_CHECKERBOARD_COLS,
  DEFAULT_CHECKERBOARD_ROWS,
  DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
  DEFAULT_CIRCLES_COLS,
  DEFAULT_CIRCLES_DIAMETER_M,
  DEFAULT_CIRCLES_ROWS,
  DEFAULT_CIRCLES_SPACING_M,
  getCameraDisplayRotationDeg,
  GOOD_CALIBRATION_RMS_PX,
  MAX_CHARUCO_DIM,
  MAX_CHARUCO_MARKER_RATIO,
  MAX_CHARUCO_SQUARE_SIZE_M,
  MAX_CHECKERBOARD_DIM,
  MAX_CHECKERBOARD_SQUARE_SIZE_M,
  MAX_CIRCLES_COLS,
  MAX_CIRCLES_ROWS,
  MAX_CIRCLES_SPACING_M,
  MIN_CHARUCO_DIM,
  MIN_CHARUCO_SQUARE_SIZE_M,
  MIN_CHECKERBOARD_DIM,
  MIN_CHECKERBOARD_SQUARE_SIZE_M,
  MIN_CIRCLES_COLS,
  MIN_CIRCLES_ROWS,
  MIN_CIRCLES_SPACING_M,
  MS_PER_S,
  POOR_CALIBRATION_RMS_PX,
  type ArucoDictionaryId,
  type CalibrationBoardSpec,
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
import {getArucoDictionary, isArucoDictionaryId} from './arucoDictionaries';
import {AsymmetricCirclesConfigSection} from './AsymmetricCirclesConfigSection';
import {
  MAX_CIRCLES_DIAMETER_RATIO,
  MIN_CIRCLES_DIAMETER_RATIO,
  type CirclesGridPaperSize,
} from './asymmetricCirclesSvg';
import {CharucoConfigSection} from './CharucoConfigSection';
import type {CharucoPaperSize} from './charucoSvg';
import {
  checkCheckerboardPaperFit,
  MM_PER_M,
  type CheckerboardPaperSize,
  type CheckerboardSvgSpec,
} from './checkerboardSvg';
import {CheckerboardConfigSection} from './CheckerboardConfigSection';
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
  getLastError?: () => string | null;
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
const DEFAULT_CHECKERBOARD_SQUARE_SIZE_MM = DEFAULT_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
const MIN_CHECKERBOARD_SQUARE_SIZE_MM = MIN_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
const MAX_CHECKERBOARD_SQUARE_SIZE_MM = MAX_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
const DEFAULT_CHARUCO_SQUARE_SIZE_MM = DEFAULT_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
const MIN_CHARUCO_SQUARE_SIZE_MM = MIN_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
const MAX_CHARUCO_SQUARE_SIZE_MM = MAX_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
const DEFAULT_CHARUCO_MARKER_SIZE_MM = DEFAULT_CHARUCO_MARKER_SIZE_M * MM_PER_M;
const DEFAULT_CHARUCO_DICT: ArucoDictionaryId = '5x5_100';
const DEFAULT_CIRCLES_SPACING_MM = DEFAULT_CIRCLES_SPACING_M * MM_PER_M;
const MIN_CIRCLES_SPACING_MM = MIN_CIRCLES_SPACING_M * MM_PER_M;
const MAX_CIRCLES_SPACING_MM = MAX_CIRCLES_SPACING_M * MM_PER_M;
const DEFAULT_CIRCLES_DIAMETER_MM = DEFAULT_CIRCLES_DIAMETER_M * MM_PER_M;
const SQUARE_SIZE_M_DECIMALS = 6;
const MARKER_RATIO_TOLERANCE = 1e-6;

// Hands-free Auto-Capture cadence (relies on backend duplicate-pose rejection while user sweeps zones).
export const AUTO_CAPTURE_INTERVAL_MS = 1500;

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

export function hasKnownRms(rmsPx: number | null | undefined): rmsPx is number {
  return typeof rmsPx === 'number' && Number.isFinite(rmsPx) && rmsPx >= 0;
}

export function formatCalibrationRms(
  rmsPx: number | null | undefined,
  options: {suffix?: string; unknownLabel?: string} = {},
): string {
  const {suffix = ' px', unknownLabel = 'unknown'} = options;
  return hasKnownRms(rmsPx) ? `${rmsPx.toFixed(3)}${suffix}` : unknownLabel;
}

/**
 * Resolves the effective calibration verdict fail-closed against RMS thresholds:
 * - "Poor"/"Uncalibrated" or train/held-out RMS >= POOR_CALIBRATION_RMS_PX -> "Poor"
 * - Missing or negative RMS (< 0) -> "Unknown" (never "Good" or "Fair")
 * - Train RMS >= GOOD_CALIBRATION_RMS_PX -> at most "Fair"
 */
export function resolveCalibrationQuality(src: {
  quality_label?: string | null;
  reproj_error_px?: number | null;
  held_out_reproj_error_px?: number | null;
}): CalibrationQuality {
  const label = src.quality_label ?? null;
  if (
    label === 'Poor' ||
    label === 'Uncalibrated' ||
    (hasKnownRms(src.reproj_error_px) &&
      src.reproj_error_px >= POOR_CALIBRATION_RMS_PX) ||
    (hasKnownRms(src.held_out_reproj_error_px) &&
      src.held_out_reproj_error_px >= POOR_CALIBRATION_RMS_PX)
  ) {
    return 'Poor';
  }
  if (!hasKnownRms(src.reproj_error_px)) {
    return 'Unknown';
  }
  if (label === 'Unknown') {
    return 'Unknown';
  }
  if (label === 'Fair' || src.reproj_error_px >= GOOD_CALIBRATION_RMS_PX) {
    return 'Fair';
  }
  return 'Good';
}

export function verdictSeverity(label: CalibrationQuality): 'ok' | 'warn' | 'fault' {
  if (label === 'Good') return 'ok';
  if (label === 'Fair' || label === 'Unknown') return 'warn';
  return 'fault';
}

export function formatHeldOutRms(val: number | null | undefined): string {
  return formatCalibrationRms(val, {unknownLabel: 'Unavailable'});
}

export function formatImportCalibrationNotice(
  res: ImportCalibrationResponse,
): {message: string; severity: 'ok' | 'warn'} {
  const rec = res.calibration_record;
  const effectiveQuality = resolveCalibrationQuality(rec);
  const rmsLabel = formatCalibrationRms(rec.reproj_error_px, {
    suffix: ' px RMS',
    unknownLabel: 'unknown RMS',
  });
  const warningSuffix =
    res.quality_warning ||
    (effectiveQuality === 'Unknown'
      ? 'Warning: RMS error is unknown — verify pose accuracy before competition.'
      : '');
  return {
    message: `Imported ${res.resolution} calibration (${rec.distortion_model}, ${rmsLabel}).${warningSuffix ? ` ${warningSuffix}` : ''}`,
    severity: warningSuffix || effectiveQuality === 'Unknown' ? 'warn' : 'ok',
  };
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

export function shouldAutoCaptureRemainEnabled(state: {
  autoCaptureEnabled: boolean;
  sessionActive: boolean;
  disabled: boolean;
  readyToSolve: boolean;
}): boolean {
  return (
    state.autoCaptureEnabled &&
    state.sessionActive &&
    !state.disabled &&
    !state.readyToSolve
  );
}

export function shouldTriggerAutoCapture(state: {
  autoCaptureEnabled: boolean;
  sessionActive: boolean;
  disabled: boolean;
  busy: boolean;
  inFlight: boolean;
  readyToSolve: boolean;
  liveBoardDetected: boolean;
}): boolean {
  return (
    shouldAutoCaptureRemainEnabled(state) &&
    !state.busy &&
    !state.inFlight &&
    state.liveBoardDetected
  );
}

export function buildCalibrationStartPayload(params: {
  boardType: CalibrationBoardType;
  aprilCols: number;
  aprilRows: number;
  tagSizeM: number;
  spacingRatio: number;
  firstTagId: number;
  cbCols: number;
  cbRows: number;
  cbSquareSizeMm: number;
  charucoCols?: number;
  charucoRows?: number;
  charucoSquareSizeMm?: number;
  charucoMarkerSizeMm?: number;
  charucoDictionary?: ArucoDictionaryId;
  charucoLegacyPattern?: boolean;
  circlesCols?: number;
  circlesRows?: number;
  circlesSpacingMm?: number;
  circlesDiameterMm?: number;
  distortionModel: DistortionModel;
}): CalibrationStartRequest {
  if (params.boardType === 'checkerboard') {
    const squareSizeM = Number(
      (params.cbSquareSizeMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS),
    );
    return {
      board_type: 'checkerboard',
      cols: params.cbCols,
      rows: params.cbRows,
      square_size_m: squareSizeM,
      distortion_model: params.distortionModel,
    };
  }
  if (params.boardType === 'charuco') {
    const sqMm = params.charucoSquareSizeMm ?? DEFAULT_CHARUCO_SQUARE_SIZE_MM;
    const mkMm = params.charucoMarkerSizeMm ?? DEFAULT_CHARUCO_MARKER_SIZE_MM;
    return {
      board_type: 'charuco',
      cols: params.charucoCols ?? DEFAULT_CHARUCO_COLS,
      rows: params.charucoRows ?? DEFAULT_CHARUCO_ROWS,
      square_size_m: Number((sqMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS)),
      marker_size_m: Number((mkMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS)),
      aruco_dictionary: params.charucoDictionary ?? DEFAULT_CHARUCO_DICT,
      legacy_pattern: params.charucoLegacyPattern ?? false,
      distortion_model: params.distortionModel,
    };
  }
  if (params.boardType === 'asymmetric_circles') {
    const spMm = params.circlesSpacingMm ?? DEFAULT_CIRCLES_SPACING_MM;
    const diaMm = params.circlesDiameterMm ?? DEFAULT_CIRCLES_DIAMETER_MM;
    return {
      board_type: 'asymmetric_circles',
      cols: params.circlesCols ?? DEFAULT_CIRCLES_COLS,
      rows: params.circlesRows ?? DEFAULT_CIRCLES_ROWS,
      spacing_m: Number((spMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS)),
      circle_diameter_m: Number((diaMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS)),
      distortion_model: params.distortionModel,
    };
  }
  return {
    board_type: params.boardType,
    cols: params.boardType === 'single_tag' ? 1 : params.aprilCols,
    rows: params.boardType === 'single_tag' ? 1 : params.aprilRows,
    tag_size_m: params.tagSizeM,
    tag_spacing_ratio: params.boardType === 'single_tag' ? 0 : params.spacingRatio,
    first_tag_id: params.firstTagId,
    distortion_model: params.distortionModel,
  };
}

function initialCheckerboardSquareMm(spec?: CalibrationBoardSpec): string {
  if (spec?.board_type === 'checkerboard') {
    const sizeM = spec.square_size_m ?? spec.tag_size_m ?? DEFAULT_CHECKERBOARD_SQUARE_SIZE_M;
    if (Number.isFinite(sizeM) && sizeM > 0) {
      return String(Number((sizeM * MM_PER_M).toFixed(1)));
    }
  }
  return String(DEFAULT_CHECKERBOARD_SQUARE_SIZE_MM);
}

function initialCharucoSquareMm(spec?: CalibrationBoardSpec): string {
  if (spec?.board_type === 'charuco') {
    const sizeM = spec.square_size_m ?? DEFAULT_CHARUCO_SQUARE_SIZE_M;
    if (Number.isFinite(sizeM) && sizeM > 0) {
      return String(Number((sizeM * MM_PER_M).toFixed(2)));
    }
  }
  return String(DEFAULT_CHARUCO_SQUARE_SIZE_MM);
}

function initialCharucoMarkerMm(spec?: CalibrationBoardSpec): string {
  if (spec?.board_type === 'charuco') {
    const sizeM = spec.marker_size_m ?? DEFAULT_CHARUCO_MARKER_SIZE_M;
    if (Number.isFinite(sizeM) && sizeM > 0) {
      return String(Number((sizeM * MM_PER_M).toFixed(2)));
    }
  }
  return String(DEFAULT_CHARUCO_MARKER_SIZE_MM);
}

function initialCirclesSpacingMm(spec?: CalibrationBoardSpec): string {
  if (spec?.board_type === 'asymmetric_circles') {
    const sizeM = spec.spacing_m ?? DEFAULT_CIRCLES_SPACING_M;
    if (Number.isFinite(sizeM) && sizeM > 0) {
      return String(Number((sizeM * MM_PER_M).toFixed(2)));
    }
  }
  return String(DEFAULT_CIRCLES_SPACING_MM);
}

function initialCirclesDiameterMm(spec?: CalibrationBoardSpec): string {
  if (spec?.board_type === 'asymmetric_circles') {
    const sizeM = spec.circle_diameter_m ?? DEFAULT_CIRCLES_DIAMETER_M;
    if (Number.isFinite(sizeM) && sizeM > 0) {
      return String(Number((sizeM * MM_PER_M).toFixed(2)));
    }
  }
  return String(DEFAULT_CIRCLES_DIAMETER_MM);
}

export const CalibrationTab = memo(function CalibrationTab({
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
  getLastError,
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
  const [autoCapture, setAutoCapture] = useState(false);
  const [deletingSampleId, setDeletingSampleId] = useState<number | null>(null);
  const [importFormat, setImportFormat] = useState<CalibrationImportFormat>('auto');
  const [importFileName, setImportFileName] = useState<string>('');
  const [ioError, setIoError] = useState<string | null>(null);
  const [ioNotice, setIoNotice] = useState<string | null>(null);
  const [ioNoticeSeverity, setIoNoticeSeverity] = useState<'ok' | 'warn'>('ok');
  const [confirmOverwriteOpen, setConfirmOverwriteOpen] = useState(false);
  const overwriteDialogRef = useRef<HTMLDialogElement | null>(null);
  const autoCaptureInFlightRef = useRef(false);
  const onCaptureRef = useRef(onCapture);
  onCaptureRef.current = onCapture;
  const busyRef = useRef(busy);
  busyRef.current = busy;
  const overwriteTitleId = useId();

  const specInit = camera.calibration_session.board_spec;
  const isInitApril =
    specInit !== undefined &&
    (specInit.board_type === 'aprilgrid' || specInit.board_type === 'single_tag');
  const isInitCb = specInit?.board_type === 'checkerboard';
  const isInitCharuco = specInit?.board_type === 'charuco';
  const isInitCircles = specInit?.board_type === 'asymmetric_circles';

  const [boardType, setBoardType] = useState<CalibrationBoardType>(
    specInit?.board_type ?? 'aprilgrid',
  );
  // Keep per-board target parameters in independent state so switching
  // board types never clobbers the user's settings for another target.
  const [aprilCols, setAprilCols] = useState(
    String(isInitApril ? specInit.cols : DEFAULT_BOARD_COLS),
  );
  const [aprilRows, setAprilRows] = useState(
    String(isInitApril ? specInit.rows : DEFAULT_BOARD_ROWS),
  );
  const [tagSizeM, setTagSizeM] = useState(
    String(
      isInitApril
        ? (specInit.tag_size_m ?? DEFAULT_CALIBRATION_TAG_SIZE_M)
        : DEFAULT_CALIBRATION_TAG_SIZE_M,
    ),
  );
  const [spacingRatio, setSpacingRatio] = useState(
    String(
      isInitApril
        ? (specInit.tag_spacing_ratio ?? DEFAULT_TAG_SPACING_RATIO)
        : DEFAULT_TAG_SPACING_RATIO,
    ),
  );
  const [firstTagId, setFirstTagId] = useState(
    String(
      isInitApril
        ? (specInit.first_tag_id ?? DEFAULT_FIRST_TAG_ID)
        : DEFAULT_FIRST_TAG_ID,
    ),
  );
  const [cbCols, setCbCols] = useState(
    String(isInitCb ? specInit.cols : DEFAULT_CHECKERBOARD_COLS),
  );
  const [cbRows, setCbRows] = useState(
    String(isInitCb ? specInit.rows : DEFAULT_CHECKERBOARD_ROWS),
  );
  const [cbSquareSizeMm, setCbSquareSizeMm] = useState(
    initialCheckerboardSquareMm(specInit),
  );
  const [cbPaperSize, setCbPaperSize] = useState<CheckerboardPaperSize>('letter');

  const [chCols, setChCols] = useState(
    String(isInitCharuco ? specInit.cols : DEFAULT_CHARUCO_COLS),
  );
  const [chRows, setChRows] = useState(
    String(isInitCharuco ? specInit.rows : DEFAULT_CHARUCO_ROWS),
  );
  const [chSquareSizeMm, setChSquareSizeMm] = useState(initialCharucoSquareMm(specInit));
  const [chMarkerSizeMm, setChMarkerSizeMm] = useState(initialCharucoMarkerMm(specInit));
  const [chDictionary, setChDictionary] = useState<ArucoDictionaryId>(
    isInitCharuco && specInit.aruco_dictionary && isArucoDictionaryId(specInit.aruco_dictionary)
      ? specInit.aruco_dictionary
      : DEFAULT_CHARUCO_DICT,
  );
  const [chLegacyPattern, setChLegacyPattern] = useState<boolean>(
    isInitCharuco ? Boolean(specInit.legacy_pattern) : false,
  );
  const [chPaperSize, setChPaperSize] = useState<CharucoPaperSize>('letter');

  const [ciCols, setCiCols] = useState(
    String(isInitCircles ? specInit.cols : DEFAULT_CIRCLES_COLS),
  );
  const [ciRows, setCiRows] = useState(
    String(isInitCircles ? specInit.rows : DEFAULT_CIRCLES_ROWS),
  );
  const [ciSpacingMm, setCiSpacingMm] = useState(initialCirclesSpacingMm(specInit));
  const [ciDiameterMm, setCiDiameterMm] = useState(initialCirclesDiameterMm(specInit));
  const [ciPaperSize, setCiPaperSize] = useState<CirclesGridPaperSize>('letter');

  const [distortionModel, setDistortionModel] = useState<DistortionModel>(
    camera.calibration_session.distortion_model ?? 'brown_conrady',
  );

  useEffect(() => {
    const bs = camera.calibration_session.board_spec;
    if (bs) {
      setBoardType(bs.board_type);
      if (bs.board_type === 'checkerboard') {
        setCbCols(String(bs.cols));
        setCbRows(String(bs.rows));
        setCbSquareSizeMm(initialCheckerboardSquareMm(bs));
      } else if (bs.board_type === 'charuco') {
        setChCols(String(bs.cols));
        setChRows(String(bs.rows));
        setChSquareSizeMm(initialCharucoSquareMm(bs));
        setChMarkerSizeMm(initialCharucoMarkerMm(bs));
        if (bs.aruco_dictionary && isArucoDictionaryId(bs.aruco_dictionary)) {
          setChDictionary(bs.aruco_dictionary);
        }
        setChLegacyPattern(Boolean(bs.legacy_pattern));
      } else if (bs.board_type === 'asymmetric_circles') {
        setCiCols(String(bs.cols));
        setCiRows(String(bs.rows));
        setCiSpacingMm(initialCirclesSpacingMm(bs));
        setCiDiameterMm(initialCirclesDiameterMm(bs));
      } else {
        setAprilCols(String(bs.cols));
        setAprilRows(String(bs.rows));
        setTagSizeM(String(bs.tag_size_m ?? DEFAULT_CALIBRATION_TAG_SIZE_M));
        setSpacingRatio(String(bs.tag_spacing_ratio ?? DEFAULT_TAG_SPACING_RATIO));
        setFirstTagId(String(bs.first_tag_id ?? DEFAULT_FIRST_TAG_ID));
      }
    }
    if (camera.calibration_session.distortion_model) {
      setDistortionModel(camera.calibration_session.distortion_model);
    }
    setAutoCapture(false);
    setImportFileName('');
    setIoError(null);
    setIoNotice(null);
    setIoNoticeSeverity('ok');
  }, [camera.stable_key]);

  const activeResKey =
    camera.active_calibration_key ||
    `${camera.negotiated_mode.width || camera.requested_mode.width}x${camera.negotiated_mode.height || camera.requested_mode.height}`;
  const calEntries = Object.entries(camera.calibrations ?? {});
  const session = camera.calibration_session;
  const grid = flattenCoverageGrid(session.coverage_grid);
  const rotDeg = getCameraDisplayRotationDeg(camera.extrinsics);

  const parsedAprilCols = Math.max(
    MIN_BOARD_COLS,
    Math.min(MAX_BOARD_COLS, Math.round(Number(aprilCols) || DEFAULT_BOARD_COLS)),
  );
  const parsedAprilRows = Math.max(
    MIN_BOARD_ROWS,
    Math.min(MAX_BOARD_ROWS, Math.round(Number(aprilRows) || DEFAULT_BOARD_ROWS)),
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

  const parsedCbCols = Math.max(
    MIN_CHECKERBOARD_DIM,
    Math.min(MAX_CHECKERBOARD_DIM, Math.round(Number(cbCols) || DEFAULT_CHECKERBOARD_COLS)),
  );
  const parsedCbRows = Math.max(
    MIN_CHECKERBOARD_DIM,
    Math.min(MAX_CHECKERBOARD_DIM, Math.round(Number(cbRows) || DEFAULT_CHECKERBOARD_ROWS)),
  );
  const parsedCbSquareMm = Math.max(
    MIN_CHECKERBOARD_SQUARE_SIZE_MM,
    Math.min(
      MAX_CHECKERBOARD_SQUARE_SIZE_MM,
      Number(cbSquareSizeMm) || DEFAULT_CHECKERBOARD_SQUARE_SIZE_MM,
    ),
  );
  const parsedCbSquareM = Number(
    (parsedCbSquareMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS),
  );

  const parsedChCols = Math.max(
    MIN_CHARUCO_DIM,
    Math.min(MAX_CHARUCO_DIM, Math.round(Number(chCols) || DEFAULT_CHARUCO_COLS)),
  );
  const parsedChRows = Math.max(
    MIN_CHARUCO_DIM,
    Math.min(MAX_CHARUCO_DIM, Math.round(Number(chRows) || DEFAULT_CHARUCO_ROWS)),
  );
  const parsedChSquareMm = Math.max(
    MIN_CHARUCO_SQUARE_SIZE_MM,
    Math.min(
      MAX_CHARUCO_SQUARE_SIZE_MM,
      Number(chSquareSizeMm) || DEFAULT_CHARUCO_SQUARE_SIZE_MM,
    ),
  );
  const parsedChSquareM = Number(
    (parsedChSquareMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS),
  );
  const rawChMarkerMm = Number(chMarkerSizeMm);
  const parsedChMarkerMm =
    Number.isFinite(rawChMarkerMm) && rawChMarkerMm > 0
      ? rawChMarkerMm
      : DEFAULT_CHARUCO_MARKER_SIZE_MM;
  const parsedChMarkerM = Number(
    (parsedChMarkerMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS),
  );
  const chDictSpec = getArucoDictionary(chDictionary);
  const chRequiredMarkers = Math.floor((parsedChCols * parsedChRows) / 2);
  const chStartValid =
    chRequiredMarkers <= chDictSpec.markerCount &&
    parsedChMarkerM > 0 &&
    parsedChMarkerM <= parsedChSquareM * MAX_CHARUCO_MARKER_RATIO + MARKER_RATIO_TOLERANCE;

  const parsedCiCols = Math.max(
    MIN_CIRCLES_COLS,
    Math.min(MAX_CIRCLES_COLS, Math.round(Number(ciCols) || DEFAULT_CIRCLES_COLS)),
  );
  const parsedCiRows = Math.max(
    MIN_CIRCLES_ROWS,
    Math.min(MAX_CIRCLES_ROWS, Math.round(Number(ciRows) || DEFAULT_CIRCLES_ROWS)),
  );
  const parsedCiSpacingMm = Math.max(
    MIN_CIRCLES_SPACING_MM,
    Math.min(
      MAX_CIRCLES_SPACING_MM,
      Number(ciSpacingMm) || DEFAULT_CIRCLES_SPACING_MM,
    ),
  );
  const parsedCiSpacingM = Number(
    (parsedCiSpacingMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS),
  );
  const rawCiDiameterMm = Number(ciDiameterMm);
  const parsedCiDiameterMm =
    Number.isFinite(rawCiDiameterMm) && rawCiDiameterMm > 0
      ? rawCiDiameterMm
      : DEFAULT_CIRCLES_DIAMETER_MM;
  const parsedCiDiameterM = Number(
    (parsedCiDiameterMm / MM_PER_M).toFixed(SQUARE_SIZE_M_DECIMALS),
  );

  const currentAprilGridSpec = {
    board_type: (boardType === 'single_tag' ? 'single_tag' : 'aprilgrid') as
      | 'aprilgrid'
      | 'single_tag',
    cols: boardType === 'single_tag' ? 1 : parsedAprilCols,
    rows: boardType === 'single_tag' ? 1 : parsedAprilRows,
    tag_size_m: parsedTagM,
    tag_spacing_ratio: boardType === 'single_tag' ? 0 : parsedSpacing,
    first_tag_id: parsedFirstId,
  };
  const currentCheckerboardSpec: CheckerboardSvgSpec = {
    cols: parsedCbCols,
    rows: parsedCbRows,
    square_size_m: parsedCbSquareM,
    paper: cbPaperSize,
  };
  const paperFit = checkCheckerboardPaperFit(currentCheckerboardSpec, cbPaperSize);

  const lastBoardTagId =
    currentAprilGridSpec.first_tag_id +
    currentAprilGridSpec.cols * currentAprilGridSpec.rows -
    1;
  const svgOutOfRange =
    (boardType === 'aprilgrid' || boardType === 'single_tag') &&
    (currentAprilGridSpec.first_tag_id < 0 || lastBoardTagId > MAX_PRINTABLE_TAG_ID);
  const ciStartValid =
    parsedCiDiameterM >= parsedCiSpacingM * MIN_CIRCLES_DIAMETER_RATIO - MARKER_RATIO_TOLERANCE &&
    parsedCiDiameterM <= parsedCiSpacingM * MAX_CIRCLES_DIAMETER_RATIO + MARKER_RATIO_TOLERANCE;
  const startBlockedByBoard =
    (boardType === 'charuco' && !chStartValid) ||
    (boardType === 'asymmetric_circles' && !ciStartValid);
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
      if (!doc) {
        setIoError(getLastError?.() || 'Calibration export failed.');
        return;
      }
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
      setIoNoticeSeverity('ok');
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
      let parsed: unknown;
      try {
        parsed = JSON.parse(text) as unknown;
      } catch (parseErr) {
        setIoError(
          `Could not parse calibration JSON: ${parseErr instanceof Error ? parseErr.message : String(parseErr)}`,
        );
        return;
      }
      const res = await onImportJson(importFormat, parsed);
      if (res?.ok) {
        const notice = formatImportCalibrationNotice(res);
        setIoNoticeSeverity(notice.severity);
        setIoNotice(notice.message);
      } else {
        setIoError(getLastError?.() || 'Calibration import failed.');
      }
    } catch (err) {
      setIoError(
        err instanceof Error ? err.message : String(err),
      );
    } finally {
      setBusy(false);
    }
  }

  const samples = session.samples ?? [];

  const liveDetected = Boolean(session.live_board_detected);
  const liveDetectedRef = useRef(liveDetected);
  liveDetectedRef.current = liveDetected;
  const liveTags = session.live_matched_tags ?? 0;
  const liveCorners = session.live_matched_corners ?? 0;
  const activeBoardType: CalibrationBoardType = session.active
    ? (session.board_spec?.board_type ?? boardType)
    : boardType;
  const activeCbCols =
    session.active && session.board_spec?.board_type === 'checkerboard'
      ? session.board_spec.cols
      : parsedCbCols;
  const activeCbRows =
    session.active && session.board_spec?.board_type === 'checkerboard'
      ? session.board_spec.rows
      : parsedCbRows;
  const expectedCbCorners = activeCbCols * activeCbRows;
  const activeCiCols =
    session.active && session.board_spec?.board_type === 'asymmetric_circles'
      ? session.board_spec.cols
      : parsedCiCols;
  const activeCiRows =
    session.active && session.board_spec?.board_type === 'asymmetric_circles'
      ? session.board_spec.rows
      : parsedCiRows;
  const expectedCircleCenters = activeCiCols * activeCiRows;

  // Auto-disable hands-free Auto-Capture if session stops, Match Lock activates, or coverage completes.
  useEffect(() => {
    if (
      autoCapture &&
      !shouldAutoCaptureRemainEnabled({
        autoCaptureEnabled: autoCapture,
        sessionActive: session.active,
        disabled,
        readyToSolve: session.ready_to_solve,
      })
    ) {
      setAutoCapture(false);
    }
  }, [autoCapture, session.active, disabled, session.ready_to_solve]);

  // Hands-free Auto-Capture timer (non-overlapping single-in-flight capture attempts on steady cooldown).
  useEffect(() => {
    if (
      !shouldAutoCaptureRemainEnabled({
        autoCaptureEnabled: autoCapture,
        sessionActive: session.active,
        disabled,
        readyToSolve: session.ready_to_solve,
      })
    ) {
      return;
    }
    const timerId = globalThis.setInterval(() => {
      if (
        !shouldTriggerAutoCapture({
          autoCaptureEnabled: true,
          sessionActive: true,
          disabled,
          busy: busyRef.current,
          inFlight: autoCaptureInFlightRef.current,
          readyToSolve: false,
          liveBoardDetected: liveDetectedRef.current,
        })
      ) {
        return;
      }
      autoCaptureInFlightRef.current = true;
      void runAction(() => onCaptureRef.current()).finally(() => {
        autoCaptureInFlightRef.current = false;
      });
    }, AUTO_CAPTURE_INTERVAL_MS);
    return () => globalThis.clearInterval(timerId);
  }, [autoCapture, session.active, disabled, session.ready_to_solve]);

  const boardLegendText =
    boardType === 'checkerboard'
      ? 'Target Board · Checkerboard'
      : boardType === 'charuco'
        ? 'Target Board · ChArUco'
        : boardType === 'asymmetric_circles'
          ? 'Target Board · Asymmetric Circles'
          : boardType === 'single_tag'
            ? 'Target Board · Single AprilTag'
            : 'Target Board · AprilGrid (tag36h11)';

  const boardHelpTip =
    boardType === 'checkerboard'
      ? 'Print at 100% / Actual Size on US Letter or A4, verify the 100 mm scale bar, and mount flat on rigid backing.'
      : boardType === 'charuco'
        ? 'OpenCV-compatible ChArUco board for wide-angle / fisheye calibration — works even when partially past the image edge.'
        : boardType === 'asymmetric_circles'
          ? 'OpenCV Asymmetric Circles Grid for sub-pixel blob centroid calibration that tolerates slight lens defocus.'
          : 'Use a flat, rigid AprilGrid (tag36h11) board for accurate lens distortion modeling. Measure the black border width after printing.';

  const liveStatusTitle = (() => {
    if (activeBoardType === 'checkerboard') {
      return liveDetected
        ? `Checkerboard detected (${liveCorners}/${expectedCbCorners} corners)`
        : 'No checkerboard detected — hold printed pattern flat in view';
    }
    if (activeBoardType === 'charuco') {
      return liveDetected
        ? `ChArUco detected (${liveTags} ${liveTags === 1 ? 'marker' : 'markers'}, ${liveCorners} ${liveCorners === 1 ? 'corner' : 'corners'})`
        : 'No ChArUco board detected — hold printed pattern in view';
    }
    if (activeBoardType === 'asymmetric_circles') {
      return liveDetected
        ? `Circles grid detected (${liveCorners}/${expectedCircleCenters} centers)`
        : 'No circles grid detected — hold printed pattern flat in view';
    }
    return liveDetected
      ? `Board detected: ${liveTags} ${liveTags === 1 ? 'tag' : 'tags'} / ${liveCorners} corners`
      : 'No calibration board in view';
  })();

  const liveStatusDetail = (() => {
    if (activeBoardType === 'checkerboard') {
      return liveDetected
        ? 'Hold the printed checkerboard steady and click Capture Sample.'
        : `Keep all ${activeCbCols}×${activeCbRows} inner corners (${activeCbCols + 1}×${activeCbRows + 1} squares) clearly visible with even lighting and a clean white border.`;
    }
    if (activeBoardType === 'charuco') {
      return liveDetected
        ? 'Partial board views near image edges are supported — hold steady and click Capture Sample.'
        : 'Show at least 6 interior ChArUco corners adjacent to decoded ArUco markers clearly inside the frame.';
    }
    if (activeBoardType === 'asymmetric_circles') {
      return liveDetected
        ? 'Hold the circles grid steady and click Capture Sample.'
        : `Keep all ${activeCiCols}×${activeCiRows} (${expectedCircleCenters}) dark circles visible against a clean white surround.`;
    }
    return liveDetected
      ? 'Hold the target steady and click Capture Sample.'
      : `Show AprilGrid tag36h11 IDs ${currentAprilGridSpec.first_tag_id}–${
          currentAprilGridSpec.first_tag_id +
          currentAprilGridSpec.cols * currentAprilGridSpec.rows -
          1
        } clearly inside the frame.`;
  })();

  const fallbackGuidanceText =
    activeBoardType === 'checkerboard'
      ? 'Move checkerboard pattern to an uncovered zone and click Capture Sample.'
      : activeBoardType === 'charuco'
        ? 'Move ChArUco board to an uncovered zone (edges and corners welcome) and click Capture Sample.'
        : activeBoardType === 'asymmetric_circles'
          ? 'Move asymmetric circles grid to an uncovered zone and click Capture Sample.'
          : 'Move AprilGrid board to an uncovered zone and click Capture Sample.';

  const boardConfigFieldset = (
    <fieldset className="fieldset-box">
      <legend>{boardLegendText}</legend>

      <div className="grid-2">
        <div className="field-group">
          <div className="field-label-group">
            <span className="field-label-group-lead">
              <label htmlFor={boardTypeId} className="field-label">
                Target Board
              </label>
              <span
                className="label-help-tip"
                title={boardHelpTip}
                aria-label={boardHelpTip}
              >
                ?
              </span>
            </span>
          </div>
          <select
            id={boardTypeId}
            className="field-select"
            value={boardType}
            disabled={disabled || busy || session.active}
            onChange={(e) =>
              setBoardType(e.target.value as CalibrationBoardType)
            }
          >
            <option value="aprilgrid">AprilGrid (Multi-Tag)</option>
            <option value="checkerboard">Checkerboard (Printable Paper)</option>
            <option value="charuco">ChArUco (Partial-Occlusion / OpenCV)</option>
            <option value="asymmetric_circles">
              Asymmetric Circles Grid (Defocus-Tolerant)
            </option>
            <option value="single_tag">Single AprilTag (Quick)</option>
          </select>
        </div>

        <div className="field-group">
          <div className="field-label-group">
            <span className="field-label-group-lead">
              <label htmlFor={distModelId} className="field-label">
                Distortion Model
              </label>
              <span
                className="label-help-tip"
                title="Brown-Conrady (standard / OV9281), Kannala-Brandt (wide fisheye), or Pinhole (zero distortion)."
                aria-label="Brown-Conrady for standard lenses, Kannala-Brandt for wide fisheye, or Pinhole for zero distortion."
              >
                ?
              </span>
            </span>
          </div>
          <select
            id={distModelId}
            className="field-select"
            value={distortionModel}
            disabled={disabled || busy || session.active}
            onChange={(e) =>
              setDistortionModel(e.target.value as DistortionModel)
            }
          >
            <option value="brown_conrady">Brown-Conrady (Std)</option>
            <option value="kannala_brandt">Kannala-Brandt</option>
            <option value="pinhole">Pinhole (None)</option>
          </select>
        </div>
      </div>

      {boardType === 'checkerboard' ? (
        <CheckerboardConfigSection
          cols={cbCols}
          rows={cbRows}
          squareSizeMm={cbSquareSizeMm}
          paperSize={cbPaperSize}
          parsedCols={parsedCbCols}
          parsedRows={parsedCbRows}
          parsedSquareMm={parsedCbSquareMm}
          parsedSquareM={parsedCbSquareM}
          paperFit={paperFit}
          spec={currentCheckerboardSpec}
          inputsDisabled={disabled || busy || session.active}
          onChangeCols={setCbCols}
          onChangeRows={setCbRows}
          onChangeSquareSizeMm={setCbSquareSizeMm}
          onChangePaperSize={setCbPaperSize}
        />
      ) : boardType === 'charuco' ? (
        <CharucoConfigSection
          cols={chCols}
          rows={chRows}
          squareSizeMm={chSquareSizeMm}
          markerSizeMm={chMarkerSizeMm}
          dictionary={chDictionary}
          legacyPattern={chLegacyPattern}
          paperSize={chPaperSize}
          parsedCols={parsedChCols}
          parsedRows={parsedChRows}
          parsedSquareMm={parsedChSquareMm}
          parsedSquareM={parsedChSquareM}
          parsedMarkerMm={parsedChMarkerMm}
          parsedMarkerM={parsedChMarkerM}
          inputsDisabled={disabled || busy || session.active}
          onChangeCols={setChCols}
          onChangeRows={setChRows}
          onChangeSquareSizeMm={setChSquareSizeMm}
          onChangeMarkerSizeMm={setChMarkerSizeMm}
          onChangeDictionary={setChDictionary}
          onChangeLegacyPattern={setChLegacyPattern}
          onChangePaperSize={setChPaperSize}
        />
      ) : boardType === 'asymmetric_circles' ? (
        <AsymmetricCirclesConfigSection
          cols={ciCols}
          rows={ciRows}
          spacingMm={ciSpacingMm}
          diameterMm={ciDiameterMm}
          paperSize={ciPaperSize}
          parsedCols={parsedCiCols}
          parsedRows={parsedCiRows}
          parsedSpacingMm={parsedCiSpacingMm}
          parsedSpacingM={parsedCiSpacingM}
          parsedDiameterMm={parsedCiDiameterMm}
          parsedDiameterM={parsedCiDiameterM}
          inputsDisabled={disabled || busy || session.active}
          onChangeCols={setCiCols}
          onChangeRows={setCiRows}
          onChangeSpacingMm={setCiSpacingMm}
          onChangeDiameterMm={setCiDiameterMm}
          onChangePaperSize={setCiPaperSize}
        />
      ) : (
        <>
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
                    value={aprilCols}
                    disabled={disabled || busy || session.active}
                    onChange={(e) => setAprilCols(e.target.value)}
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
                    value={aprilRows}
                    disabled={disabled || busy || session.active}
                    onChange={(e) => setAprilRows(e.target.value)}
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
                  This board uses IDs {currentAprilGridSpec.first_tag_id}–{lastBoardTagId}. Solver sessions still support IDs {MIN_FIRST_TAG_ID}–{MAX_SOLVER_TAG_ID}, but SVG download/print is disabled above ID {MAX_PRINTABLE_TAG_ID} to prevent emitting wrong tag patterns.
                </p>
              </div>
            </div>
          )}

          <div className="btn-row-split">
            <button
              type="button"
              className="btn btn-compact"
              disabled={svgOutOfRange}
              title="Print Target (100% Scale)"
              onClick={() => printAprilGridSvg(currentAprilGridSpec)}
            >
              <IconPrinter size={15} />
              <span>Print Target</span>
            </button>
            <button
              type="button"
              className="btn btn-compact"
              disabled={svgOutOfRange}
              title="Download AprilGrid SVG Target"
              onClick={() => downloadAprilGridSvg(currentAprilGridSpec)}
            >
              <IconDownload size={15} />
              <span>Download SVG</span>
            </button>
          </div>
        </>
      )}
    </fieldset>
  );

  const activeSessionFieldset = (
    <fieldset className="fieldset-box">
      <legend>Active Calibration Session</legend>

      <div className="stack-sm">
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
              <span className="alert-title">{liveStatusTitle}</span>
              <p className="alert-detail">{liveStatusDetail}</p>
            </div>
          </div>

          <div className="cal-instruction-box" role="status" aria-live="polite">
            <div className="row-wrap">
              <IconCrosshair size={18} />
              <span>
                Next step: {session.guidance || fallbackGuidanceText}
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
                className={`btn${autoCapture ? ' btn-primary' : ''}`}
                aria-pressed={autoCapture}
                disabled={disabled || busy || session.ready_to_solve}
                onClick={() => setAutoCapture((prev) => !prev)}
              >
                {autoCapture ? 'Auto-Capture: ON' : 'Auto-Capture'}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={disabled || busy || !session.ready_to_solve}
                onClick={() => {
                  setAutoCapture(false);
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
                onClick={() => {
                  setAutoCapture(false);
                  void runAction(onCancel);
                }}
              >
                Cancel
              </button>
            </div>
            {autoCapture && (
              <p className="field-hint" role="status" aria-live="polite">
                Auto-capture active — hold steady in each zone (
                {(AUTO_CAPTURE_INTERVAL_MS / MS_PER_S).toFixed(1)} s interval; duplicate
                poses are skipped automatically).
              </p>
            )}
          </div>
    </fieldset>
  );

  const sessionResultsSection = (
    <>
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
                          {formatCalibrationRms(s.reproj_error_px, {
                            unknownLabel: 'Pending',
                          })}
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
          const effectiveQuality = resolveCalibrationQuality({
            quality_label: session.last_quality_label,
            reproj_error_px: session.last_reproj_error_px,
            held_out_reproj_error_px: session.held_out_reproj_error_px,
          });
          const formattedTrainRms = formatCalibrationRms(
            session.last_reproj_error_px,
          );
          const isFault = applyRejected || effectiveQuality === 'Poor';
          const bannerClass = isFault
            ? 'alert-banner-fault'
            : effectiveQuality === 'Good'
              ? 'alert-banner-ok'
              : 'alert-banner-warn';
          return (
            <div className={`alert-banner ${bannerClass}`} role={isFault ? 'alert' : 'status'}>
              <span className="alert-icon">
                {!applyRejected && effectiveQuality === 'Good' ? (
                  <IconCheckCircle size={18} />
                ) : (
                  <IconAlertTriangle size={18} />
                )}
              </span>
              <div className="alert-body">
                <span className="alert-title">
                  Last Solve Result: {formattedTrainRms} —{' '}
                  {effectiveQuality.toUpperCase()}
                  {applyRejected ? ' (NOT APPLIED TO ACTIVE CONFIG)' : ''}
                </span>
                <table className="readback-table" style={{marginBlock: '6px'}}>
                  <tbody>
                    <tr>
                      <th scope="row">Training RMS</th>
                      <td className="mono">{formattedTrainRms}</td>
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
                    ? `Re-run calibration with a multi-point board (AprilGrid or Checkerboard) covering all ${CALIBRATION_GRID_CELLS} zones and varied tilt before using this camera for pose.`
                    : effectiveQuality === 'Good'
                      ? `Reprojection error < ${GOOD_CALIBRATION_RMS_PX.toFixed(2)} px. Click Save to Mac mini above so this calibration persists across power cycles.`
                      : effectiveQuality === 'Fair'
                        ? `Reprojection error ${GOOD_CALIBRATION_RMS_PX.toFixed(2)}–${POOR_CALIBRATION_RMS_PX.toFixed(2)} px. Usable, or re-run with steadier captures near image corners.`
                        : effectiveQuality === 'Unknown'
                          ? 'Reprojection RMS is unknown — verify pose accuracy before competition.'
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
    </>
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
          {activeSessionFieldset}
          {sessionResultsSection}
          <details className="panel-disclosure">
            <summary>
              <span>Active Target Board Settings</span>
              <span className="field-hint mono" style={{marginInlineStart: 'auto'}}>
                {activeBoardType}
              </span>
            </summary>
            <div className="panel-disclosure-body">{boardConfigFieldset}</div>
          </details>
        </>
      ) : (
        <>
          {boardConfigFieldset}
          {sessionResultsSection}
        </>
      )}

      {/* Saved Calibrations Table + Collapsible OpenCV / PhotonVision JSON Import/Export */}
      <div className="stack-sm">
        <h3 id={calTableId} className="section-subheading">
          Saved Calibrations for {camera.name}
        </h3>

        {ioError && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconAlertTriangle size={16} />
            </span>
            <p className="alert-detail">{ioError}</p>
          </div>
        )}
        {ioNotice && (
          <div
            className={`alert-banner ${
              ioNoticeSeverity === 'warn' ? 'alert-banner-warn' : 'alert-banner-ok'
            }`}
            role="status"
          >
            <span className="alert-icon">
              {ioNoticeSeverity === 'warn' ? (
                <IconAlertTriangle size={16} />
              ) : (
                <IconCheckCircle size={16} />
              )}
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
                  const effectiveQuality = resolveCalibrationQuality(entry);
                  const heldOutStr = formatCalibrationRms(
                    entry.held_out_reproj_error_px,
                    {unknownLabel: '—'},
                  );
                  const hasUnc = hasSchurUncertainty(entry);
                  return (
                    <tr key={resKey} className={isActive ? 'row-active' : undefined}>
                      <th scope="row">
                        {resKey}
                        {isActive && ' (Active)'}
                      </th>
                      <td data-label="Train / CV RMS" className="mono">
                        {formatCalibrationRms(entry.reproj_error_px)} / {heldOutStr}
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
                          severity={verdictSeverity(effectiveQuality)}
                          label={effectiveQuality.toUpperCase()}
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

        {/* Collapsible OpenCV / PhotonVision JSON Import & Export */}
        <details className="panel-disclosure">
          <summary>
            <span>Import / Export Calibration JSON</span>
          </summary>
          <div className="panel-disclosure-body stack-sm">
            <div className="field-group">
              <span className="field-label">Export Calibration JSON</span>
              <div className="btn-row-split">
                <button
                  type="button"
                  className="btn btn-compact"
                  aria-label="Export OpenCV JSON"
                  disabled={busy || calEntries.length === 0}
                  onClick={() => void handleExportCalibration('opencv')}
                >
                  <IconDownload size={14} />
                  <span>OpenCV</span>
                </button>
                <button
                  type="button"
                  className="btn btn-compact"
                  aria-label="Export PhotonVision JSON"
                  disabled={busy || calEntries.length === 0}
                  onClick={() => void handleExportCalibration('photonvision')}
                >
                  <IconDownload size={14} />
                  <span>PhotonVision</span>
                </button>
              </div>
            </div>

            <div className="field-group">
              <label htmlFor={importFormatId} className="field-label">
                Import Format
              </label>
              <select
                id={importFormatId}
                className="field-select"
                value={importFormat}
                disabled={disabled || busy}
                onChange={(e) => setImportFormat(e.target.value as CalibrationImportFormat)}
              >
                <option value="auto">Auto-detect (OpenCV / PhotonVision)</option>
                <option value="opencv">OpenCV JSON</option>
                <option value="photonvision">PhotonVision JSON</option>
              </select>
            </div>

            <div className="file-picker-row">
              <label className="file-picker-btn" htmlFor={importFileId}>
                <IconUpload size={14} />
                <span>Import JSON…</span>
                <input
                  id={importFileId}
                  type="file"
                  accept=".json,application/json"
                  disabled={disabled || busy}
                  onChange={(e) => {
                    const file = e.target.files?.[0] ?? null;
                    setImportFileName(file?.name ?? '');
                    e.target.value = '';
                    void handleImportCalibrationFile(file);
                  }}
                />
              </label>
              <span className="file-picker-name">
                {importFileName || 'No file selected'}
              </span>
            </div>
          </div>
        </details>
      </div>

      {/* Pinned Drawer Footer: Start Calibration always stays visible above the fold */}
      {!session.active && (
        <div className="drawer-sticky-footer">
          <button
            type="button"
            className="btn btn-primary"
            style={{inlineSize: '100%'}}
            disabled={disabled || busy || startBlockedByBoard}
            onClick={() =>
              void runAction(() =>
                onStart(
                  buildCalibrationStartPayload({
                    boardType,
                    aprilCols: parsedAprilCols,
                    aprilRows: parsedAprilRows,
                    tagSizeM: parsedTagM,
                    spacingRatio: parsedSpacing,
                    firstTagId: parsedFirstId,
                    cbCols: parsedCbCols,
                    cbRows: parsedCbRows,
                    cbSquareSizeMm: parsedCbSquareMm,
                    charucoCols: parsedChCols,
                    charucoRows: parsedChRows,
                    charucoSquareSizeMm: parsedChSquareMm,
                    charucoMarkerSizeMm: parsedChMarkerMm,
                    charucoDictionary: chDictionary,
                    charucoLegacyPattern: chLegacyPattern,
                    circlesCols: parsedCiCols,
                    circlesRows: parsedCiRows,
                    circlesSpacingMm: parsedCiSpacingMm,
                    circlesDiameterMm: parsedCiDiameterMm,
                    distortionModel,
                  }),
                ),
              )
            }
          >
            <IconCrosshair size={16} />
            <span>Start Calibration ({activeResKey})</span>
          </button>
        </div>
      )}

      <dialog
        ref={overwriteDialogRef}
        className="modal-dialog"
        aria-labelledby={overwriteTitleId}
      >
        <div className="modal-header">
          <h2 id={overwriteTitleId} className="row-wrap">
            <IconAlertTriangle size={18} />
            <span>Overwrite Existing Calibration?</span>
          </h2>
        </div>
        <div className="modal-body">
          <p className="alert-detail">
            Camera <strong>{camera.name}</strong> already has a saved{' '}
            <strong>
              {existingCalibration
                ? resolveCalibrationQuality(existingCalibration)
                : ''}
            </strong>{' '}
            calibration for <code>{activeResKey}</code> (
            {existingCalibration
              ? formatCalibrationRms(existingCalibration.reproj_error_px, {
                  suffix: ' px RMS',
                  unknownLabel: 'unknown RMS',
                })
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
});
