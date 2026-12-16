import {useId} from 'react';
import {
  DEFAULT_CHARUCO_COLS,
  DEFAULT_CHARUCO_MARKER_SIZE_M,
  DEFAULT_CHARUCO_ROWS,
  DEFAULT_CHARUCO_SQUARE_SIZE_M,
  MAX_CHARUCO_DIM,
  MAX_CHARUCO_MARKER_RATIO,
  MAX_CHARUCO_SQUARE_SIZE_M,
  MIN_CHARUCO_DIM,
  MIN_CHARUCO_SQUARE_SIZE_M,
  type ArucoDictionaryId,
} from '../types';
import {
  ARUCO_DICTIONARIES,
  ARUCO_DICTIONARY_IDS,
  getArucoDictionary,
} from './arucoDictionaries';
import {StatusBadge} from './CameraFaultBanners';
import {
  CHARUCO_PAPERS,
  checkCharucoPaperFit,
  DEFAULT_CHARUCO_MARKER_RATIO,
  downloadCharucoSvg,
  MIN_CHARUCO_MARKER_RATIO,
  MM_PER_M,
  printCharucoSvg,
  type CharucoPaperSize,
  type CharucoPreset,
  type CharucoSvgSpec,
} from './charucoSvg';
import {IconAlertTriangle, IconDownload, IconPrinter} from './Icons';

const MIN_CHARUCO_SQUARE_SIZE_MM = MIN_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
const MAX_CHARUCO_SQUARE_SIZE_MM = MAX_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
const CHARUCO_SQUARE_STEP_MM = 0.1;
const CHARUCO_MARKER_STEP_MM = 0.05;
const PRESET_MATCH_EPSILON_MM = 0.05;
const RATIO_TOLERANCE = 1e-6;

// Quick presets for ChArUco UI (both fit US Letter & A4 landscape).
const PHOTONVISION_PRESET_COLS = 7;
const PHOTONVISION_PRESET_ROWS = 5;
const PHOTONVISION_PRESET_SQUARE_SIZE_M = 0.03; // 30 mm -> 210x150 mm
const PHOTONVISION_PRESET_MARKER_SIZE_M = 0.0225; // 22.5 mm (0.75x square)

export const CHARUCO_UI_PRESETS: readonly CharucoPreset[] = [
  {
    id: 'letter-a4-9x6',
    label: '9×6 · 25 mm Letter/A4',
    squares_x: DEFAULT_CHARUCO_COLS,
    squares_y: DEFAULT_CHARUCO_ROWS,
    square_size_m: DEFAULT_CHARUCO_SQUARE_SIZE_M,
    marker_size_m: DEFAULT_CHARUCO_MARKER_SIZE_M,
    dictionary: '5x5_100',
    legacy_pattern: false,
  },
  {
    id: 'photonvision-7x5',
    label: '7×5 · 30 mm PhotonVision',
    squares_x: PHOTONVISION_PRESET_COLS,
    squares_y: PHOTONVISION_PRESET_ROWS,
    square_size_m: PHOTONVISION_PRESET_SQUARE_SIZE_M,
    marker_size_m: PHOTONVISION_PRESET_MARKER_SIZE_M,
    dictionary: '5x5_100',
    legacy_pattern: true,
  },
];

export interface CharucoConfigSectionProps {
  cols: string;
  rows: string;
  squareSizeMm: string;
  markerSizeMm: string;
  dictionary: ArucoDictionaryId;
  legacyPattern: boolean;
  paperSize: CharucoPaperSize;
  parsedCols: number;
  parsedRows: number;
  parsedSquareMm: number;
  parsedSquareM: number;
  parsedMarkerMm: number;
  parsedMarkerM: number;
  inputsDisabled: boolean;
  onChangeCols: (val: string) => void;
  onChangeRows: (val: string) => void;
  onChangeSquareSizeMm: (val: string) => void;
  onChangeMarkerSizeMm: (val: string) => void;
  onChangeDictionary: (dict: ArucoDictionaryId) => void;
  onChangeLegacyPattern: (legacy: boolean) => void;
  onChangePaperSize: (paper: CharucoPaperSize) => void;
}

export function CharucoConfigSection({
  cols,
  rows,
  squareSizeMm,
  markerSizeMm,
  dictionary,
  legacyPattern,
  paperSize,
  parsedCols,
  parsedRows,
  parsedSquareMm,
  parsedSquareM,
  parsedMarkerMm,
  parsedMarkerM,
  inputsDisabled,
  onChangeCols,
  onChangeRows,
  onChangeSquareSizeMm,
  onChangeMarkerSizeMm,
  onChangeDictionary,
  onChangeLegacyPattern,
  onChangePaperSize,
}: CharucoConfigSectionProps) {
  const colsId = useId();
  const rowsId = useId();
  const squareSizeId = useId();
  const markerSizeId = useId();
  const dictId = useId();
  const paperId = useId();
  const legacyId = useId();

  const dictSpec = getArucoDictionary(dictionary);
  const innerCols = parsedCols - 1;
  const innerRows = parsedRows - 1;
  const innerCorners = innerCols * innerRows;
  const markerCount = Math.floor((parsedCols * parsedRows) / 2);
  const markerRatio = parsedSquareMm > 0 ? parsedMarkerMm / parsedSquareMm : 0;

  const dictCapacityExceeded = markerCount > dictSpec.markerCount;
  const minMarkerMm = parsedSquareMm * MIN_CHARUCO_MARKER_RATIO;
  const maxMarkerMm = parsedSquareMm * MAX_CHARUCO_MARKER_RATIO;
  const markerRatioInvalid =
    !Number.isFinite(parsedMarkerM) ||
    parsedMarkerM < parsedSquareM * MIN_CHARUCO_MARKER_RATIO - RATIO_TOLERANCE ||
    parsedMarkerM > parsedSquareM * MAX_CHARUCO_MARKER_RATIO + RATIO_TOLERANCE;
  const dimsValid =
    Number.isInteger(parsedCols) &&
    parsedCols >= MIN_CHARUCO_DIM &&
    parsedCols <= MAX_CHARUCO_DIM &&
    Number.isInteger(parsedRows) &&
    parsedRows >= MIN_CHARUCO_DIM &&
    parsedRows <= MAX_CHARUCO_DIM &&
    Number.isFinite(parsedSquareM) &&
    parsedSquareM >= MIN_CHARUCO_SQUARE_SIZE_M &&
    parsedSquareM <= MAX_CHARUCO_SQUARE_SIZE_M;

  const svgSpec: CharucoSvgSpec = {
    squares_x: parsedCols,
    squares_y: parsedRows,
    square_size_m: parsedSquareM,
    marker_size_m: parsedMarkerM,
    dictionary,
    legacy_pattern: legacyPattern,
    paper_size: paperSize,
  };

  const canRenderSvg = dimsValid && !dictCapacityExceeded && !markerRatioInvalid;
  const paperFit = canRenderSvg ? checkCharucoPaperFit(svgSpec, paperSize) : null;
  const selectedPaperLabel = CHARUCO_PAPERS[paperSize].label;
  const selectedPaperShort = paperSize === 'letter' ? 'US Letter' : 'A4';

  function applyFitToPaper(recommendedSquareMm: number): void {
    const safeRatio =
      markerRatio >= MIN_CHARUCO_MARKER_RATIO && markerRatio <= MAX_CHARUCO_MARKER_RATIO
        ? markerRatio
        : DEFAULT_CHARUCO_MARKER_RATIO;
    const nextMarkerMm = Number((recommendedSquareMm * safeRatio).toFixed(2));
    onChangeSquareSizeMm(String(recommendedSquareMm));
    onChangeMarkerSizeMm(String(nextMarkerMm));
  }

  return (
    <div className="stack-sm">
      <div className="cal-preset-paper-row">
        <div className="field-group">
          <span className="field-label">Normal Paper Presets</span>
          <div className="cal-preset-list">
            {CHARUCO_UI_PRESETS.map((preset) => {
              const presetSqMm = Number((preset.square_size_m * MM_PER_M).toFixed(2));
              const presetMkMm = Number((preset.marker_size_m * MM_PER_M).toFixed(2));
              const isCurrent =
                parsedCols === preset.squares_x &&
                parsedRows === preset.squares_y &&
                Math.abs(parsedSquareMm - presetSqMm) < PRESET_MATCH_EPSILON_MM &&
                Math.abs(parsedMarkerMm - presetMkMm) < PRESET_MATCH_EPSILON_MM &&
                dictionary === preset.dictionary &&
                legacyPattern === preset.legacy_pattern;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`btn btn-compact${isCurrent ? ' btn-primary' : ''}`}
                  disabled={inputsDisabled}
                  aria-pressed={isCurrent}
                  onClick={() => {
                    onChangeCols(String(preset.squares_x));
                    onChangeRows(String(preset.squares_y));
                    onChangeSquareSizeMm(String(presetSqMm));
                    onChangeMarkerSizeMm(String(presetMkMm));
                    onChangeDictionary(preset.dictionary);
                    onChangeLegacyPattern(preset.legacy_pattern);
                  }}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="field-group">
          <label htmlFor={paperId} className="field-label">
            Paper Size
          </label>
          <select
            id={paperId}
            className="field-select"
            value={paperSize}
            disabled={inputsDisabled}
            onChange={(e) => onChangePaperSize(e.target.value as CharucoPaperSize)}
          >
            <option value="letter">{CHARUCO_PAPERS.letter.label}</option>
            <option value="a4">{CHARUCO_PAPERS.a4.label}</option>
          </select>
          <span className="field-hint">Print at 100% scale</span>
        </div>
      </div>

      <div className="grid-2">
        <div className="field-group">
          <label htmlFor={colsId} className="field-label">
            Squares X
          </label>
          <span className="field-hint mono">{innerCols} inner cols</span>
          <input
            id={colsId}
            type="number"
            min={MIN_CHARUCO_DIM}
            max={MAX_CHARUCO_DIM}
            step={1}
            className="field-input field-input-mono"
            value={cols}
            disabled={inputsDisabled}
            onChange={(e) => onChangeCols(e.target.value)}
          />
        </div>

        <div className="field-group">
          <label htmlFor={rowsId} className="field-label">
            Squares Y
          </label>
          <span className="field-hint mono">{innerRows} inner rows</span>
          <input
            id={rowsId}
            type="number"
            min={MIN_CHARUCO_DIM}
            max={MAX_CHARUCO_DIM}
            step={1}
            className="field-input field-input-mono"
            value={rows}
            disabled={inputsDisabled}
            onChange={(e) => onChangeRows(e.target.value)}
          />
        </div>
      </div>

      <div className="field-group">
        <div className="field-label-group">
          <label htmlFor={dictId} className="field-label">
            Dictionary
          </label>
          <span className="field-hint mono">
            {markerCount} / {dictSpec.markerCount} markers
          </span>
        </div>
        <select
          id={dictId}
          className="field-select"
          value={dictionary}
          disabled={inputsDisabled}
          onChange={(e) => onChangeDictionary(e.target.value as ArucoDictionaryId)}
        >
          {ARUCO_DICTIONARY_IDS.map((id) => {
            const d = ARUCO_DICTIONARIES[id];
            return (
              <option key={id} value={id}>
                {d.opencvName} · {d.label}
              </option>
            );
          })}
        </select>
      </div>

      <div className="grid-2">
        <div className="field-group">
          <label htmlFor={squareSizeId} className="field-label">
            Square Size (mm)
          </label>
          <span className="field-hint mono">
            {parsedSquareM.toFixed(4)} m · {Math.round(parsedCols * parsedSquareMm)}×
            {Math.round(parsedRows * parsedSquareMm)} mm
          </span>
          <input
            id={squareSizeId}
            type="number"
            min={MIN_CHARUCO_SQUARE_SIZE_MM}
            max={MAX_CHARUCO_SQUARE_SIZE_MM}
            step={CHARUCO_SQUARE_STEP_MM}
            className="field-input field-input-mono"
            value={squareSizeMm}
            disabled={inputsDisabled}
            onChange={(e) => onChangeSquareSizeMm(e.target.value)}
          />
        </div>

        <div className="field-group">
          <label htmlFor={markerSizeId} className="field-label">
            Marker Size (mm)
          </label>
          <span className="field-hint mono">
            {parsedMarkerM.toFixed(4)} m ({markerRatio.toFixed(2)}×)
          </span>
          <input
            id={markerSizeId}
            type="number"
            min={Number(minMarkerMm.toFixed(2))}
            max={Number(maxMarkerMm.toFixed(2))}
            step={CHARUCO_MARKER_STEP_MM}
            className="field-input field-input-mono"
            value={markerSizeMm}
            disabled={inputsDisabled}
            onChange={(e) => onChangeMarkerSizeMm(e.target.value)}
          />
        </div>
      </div>

      <label htmlFor={legacyId} className="check-label">
        <input
          id={legacyId}
          type="checkbox"
          checked={legacyPattern}
          disabled={inputsDisabled}
          onChange={(e) => onChangeLegacyPattern(e.target.checked)}
        />
        <span>Legacy Pattern (OpenCV &lt;= 4.6 / PhotonVision)</span>
      </label>

      {dictCapacityExceeded && (
        <div className="alert-banner alert-banner-warn" role="status">
          <span className="alert-icon">
            <IconAlertTriangle size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              Exceeds {dictSpec.opencvName} marker capacity
            </span>
            <p className="alert-detail">
              A {parsedCols}×{parsedRows} ChArUco board requires {markerCount} markers, but{' '}
              {dictSpec.opencvName} only defines {dictSpec.markerCount}. Choose a larger
              dictionary (such as DICT_5X5_100 or DICT_6X6_250) or reduce board dimensions.
            </p>
          </div>
        </div>
      )}

      {!dictCapacityExceeded && markerRatioInvalid && (
        <div className="alert-banner alert-banner-warn" role="status">
          <span className="alert-icon">
            <IconAlertTriangle size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">Marker size out of square bounds</span>
            <p className="alert-detail">
              Marker size must be between {minMarkerMm.toFixed(2)} mm and{' '}
              {maxMarkerMm.toFixed(2)} mm ({MIN_CHARUCO_MARKER_RATIO}–
              {MAX_CHARUCO_MARKER_RATIO}× square size).
            </p>
          </div>
        </div>
      )}

      {paperFit && (
        <>
          <div className="row-wrap">
            {paperFit.fitsBothLetterAndA4 ? (
              <StatusBadge severity="ok" label="Fits US Letter & A4" />
            ) : paperFit.fitsSelectedPaper ? (
              <StatusBadge severity="ok" label={`Fits ${selectedPaperShort}`} />
            ) : (
              <StatusBadge severity="warn" label={`Exceeds ${selectedPaperShort}`} />
            )}
            <span className="field-hint mono">
              {parsedCols}×{parsedRows} squares ({innerCols}×{innerRows} = {innerCorners}{' '}
              corners, {markerCount} markers) · {paperFit.boardWidthMm.toFixed(0)}×
              {paperFit.boardHeightMm.toFixed(0)} mm ({paperFit.orientation})
            </span>
          </div>

          {!paperFit.fitsSelectedPaper && (
            <div className="alert-banner alert-banner-warn" role="status">
              <span className="alert-icon">
                <IconAlertTriangle size={18} />
              </span>
              <div className="alert-body">
                <span className="alert-title">
                  Board exceeds {selectedPaperLabel} printable area
                </span>
                <p className="alert-detail">
                  Pattern is {paperFit.boardWidthMm.toFixed(1)}×
                  {paperFit.boardHeightMm.toFixed(1)} mm; max on {selectedPaperLabel} (
                  {paperFit.orientation}) with margins &amp; scale bar is{' '}
                  {paperFit.maxBoardWidthMm.toFixed(1)}×
                  {paperFit.maxBoardHeightMm.toFixed(1)} mm (max square size{' '}
                  {paperFit.recommendedMaxSquareSizeMm.toFixed(1)} mm).
                </p>
                <div className="row-wrap" style={{marginBlockStart: '6px'}}>
                  <button
                    type="button"
                    className="btn btn-compact"
                    disabled={inputsDisabled}
                    onClick={() => applyFitToPaper(paperFit.recommendedMaxSquareSizeMm)}
                  >
                    Fit to Paper ({paperFit.recommendedMaxSquareSizeMm.toFixed(1)} mm)
                  </button>
                </div>
              </div>
            </div>
          )}
        </>
      )}

      <div className="btn-row-split">
        <button
          type="button"
          className="btn btn-compact"
          disabled={!canRenderSvg}
          onClick={() => printCharucoSvg(svgSpec)}
        >
          <IconPrinter size={15} />
          <span>Print Target</span>
        </button>
        <button
          type="button"
          className="btn btn-compact"
          disabled={!canRenderSvg}
          onClick={() => downloadCharucoSvg(svgSpec)}
        >
          <IconDownload size={15} />
          <span>Download SVG</span>
        </button>
      </div>
    </div>
  );
}
