import {useId} from 'react';
import {
  DEFAULT_CIRCLES_COLS,
  DEFAULT_CIRCLES_DIAMETER_M,
  DEFAULT_CIRCLES_ROWS,
  DEFAULT_CIRCLES_SPACING_M,
  MAX_CIRCLES_COLS,
  MAX_CIRCLES_ROWS,
  MAX_CIRCLES_SPACING_M,
  MIN_CIRCLES_COLS,
  MIN_CIRCLES_ROWS,
  MIN_CIRCLES_SPACING_M,
} from '../types';
import {
  checkAsymmetricCirclesPaperFit,
  CIRCLES_GRID_PAPERS,
  DEFAULT_CIRCLES_DIAMETER_RATIO,
  downloadAsymmetricCirclesSvg,
  MAX_CIRCLES_DIAMETER_RATIO,
  MIN_CIRCLES_DIAMETER_RATIO,
  MM_PER_M,
  printAsymmetricCirclesSvg,
  type AsymmetricCirclesPreset,
  type AsymmetricCirclesSvgSpec,
  type CirclesGridPaperSize,
} from './asymmetricCirclesSvg';
import {StatusBadge} from './CameraFaultBanners';
import {IconAlertTriangle, IconDownload, IconPrinter} from './Icons';

const MIN_CIRCLES_SPACING_MM = MIN_CIRCLES_SPACING_M * MM_PER_M;
const MAX_CIRCLES_SPACING_MM = MAX_CIRCLES_SPACING_M * MM_PER_M;
const CIRCLES_SPACING_STEP_MM = 0.1;
const CIRCLES_DIAMETER_STEP_MM = 0.1;
const PRESET_MATCH_EPSILON_MM = 0.05;
const RATIO_TOLERANCE = 1e-6;

const LARGE_PRESET_SPACING_M = 0.02; // 20 mm -> 152x212 mm (fits US Letter & A4 portrait)
const LARGE_PRESET_DIAMETER_M = 0.012; // 12 mm (0.60x)

export const ASYMMETRIC_CIRCLES_UI_PRESETS: readonly AsymmetricCirclesPreset[] = [
  {
    id: 'letter-a4-4x11',
    label: '4×11 · 18 mm Letter/A4',
    cols: DEFAULT_CIRCLES_COLS,
    rows: DEFAULT_CIRCLES_ROWS,
    spacing_m: DEFAULT_CIRCLES_SPACING_M,
    diameter_m: DEFAULT_CIRCLES_DIAMETER_M,
  },
  {
    id: 'large-4x11',
    label: '4×11 · 20 mm Large',
    cols: DEFAULT_CIRCLES_COLS,
    rows: DEFAULT_CIRCLES_ROWS,
    spacing_m: LARGE_PRESET_SPACING_M,
    diameter_m: LARGE_PRESET_DIAMETER_M,
  },
];

export interface AsymmetricCirclesConfigSectionProps {
  cols: string;
  rows: string;
  spacingMm: string;
  diameterMm: string;
  paperSize: CirclesGridPaperSize;
  parsedCols: number;
  parsedRows: number;
  parsedSpacingMm: number;
  parsedSpacingM: number;
  parsedDiameterMm: number;
  parsedDiameterM: number;
  inputsDisabled: boolean;
  onChangeCols: (val: string) => void;
  onChangeRows: (val: string) => void;
  onChangeSpacingMm: (val: string) => void;
  onChangeDiameterMm: (val: string) => void;
  onChangePaperSize: (paper: CirclesGridPaperSize) => void;
}

export function AsymmetricCirclesConfigSection({
  cols,
  rows,
  spacingMm,
  diameterMm,
  paperSize,
  parsedCols,
  parsedRows,
  parsedSpacingMm,
  parsedSpacingM,
  parsedDiameterMm,
  parsedDiameterM,
  inputsDisabled,
  onChangeCols,
  onChangeRows,
  onChangeSpacingMm,
  onChangeDiameterMm,
  onChangePaperSize,
}: AsymmetricCirclesConfigSectionProps) {
  const colsId = useId();
  const rowsId = useId();
  const spacingId = useId();
  const diameterId = useId();
  const paperId = useId();

  const circleCount = parsedCols * parsedRows;
  const diameterRatio = parsedSpacingMm > 0 ? parsedDiameterMm / parsedSpacingMm : 0;
  const minDiameterMm = parsedSpacingMm * MIN_CIRCLES_DIAMETER_RATIO;
  const maxDiameterMm = parsedSpacingMm * MAX_CIRCLES_DIAMETER_RATIO;
  const diameterRatioInvalid =
    !Number.isFinite(parsedDiameterM) ||
    parsedDiameterM < parsedSpacingM * MIN_CIRCLES_DIAMETER_RATIO - RATIO_TOLERANCE ||
    parsedDiameterM > parsedSpacingM * MAX_CIRCLES_DIAMETER_RATIO + RATIO_TOLERANCE;
  const dimsValid =
    Number.isInteger(parsedCols) &&
    parsedCols >= MIN_CIRCLES_COLS &&
    parsedCols <= MAX_CIRCLES_COLS &&
    Number.isInteger(parsedRows) &&
    parsedRows >= MIN_CIRCLES_ROWS &&
    parsedRows <= MAX_CIRCLES_ROWS &&
    Number.isFinite(parsedSpacingM) &&
    parsedSpacingM >= MIN_CIRCLES_SPACING_M &&
    parsedSpacingM <= MAX_CIRCLES_SPACING_M;

  const svgSpec: AsymmetricCirclesSvgSpec = {
    cols: parsedCols,
    rows: parsedRows,
    spacing_m: parsedSpacingM,
    diameter_m: parsedDiameterM,
    paper_size: paperSize,
  };

  const canRenderSvg = dimsValid && !diameterRatioInvalid;
  const paperFit = canRenderSvg ? checkAsymmetricCirclesPaperFit(svgSpec, paperSize) : null;
  const selectedPaperLabel = CIRCLES_GRID_PAPERS[paperSize].label;
  const selectedPaperShort = paperSize === 'letter' ? 'US Letter' : 'A4';

  function applyFitToPaper(recommendedSpacingMm: number): void {
    const safeRatio =
      diameterRatio >= MIN_CIRCLES_DIAMETER_RATIO &&
      diameterRatio <= MAX_CIRCLES_DIAMETER_RATIO
        ? diameterRatio
        : DEFAULT_CIRCLES_DIAMETER_RATIO;
    const nextDiameterMm = Number((recommendedSpacingMm * safeRatio).toFixed(2));
    onChangeSpacingMm(String(recommendedSpacingMm));
    onChangeDiameterMm(String(nextDiameterMm));
  }

  return (
    <div className="stack-sm">
      <div className="cal-preset-paper-row">
        <div className="field-group">
          <span className="field-label">Normal Paper Presets</span>
          <div className="cal-preset-list">
            {ASYMMETRIC_CIRCLES_UI_PRESETS.map((preset) => {
              const presetSpMm = Number((preset.spacing_m * MM_PER_M).toFixed(1));
              const presetDiaMm = Number((preset.diameter_m * MM_PER_M).toFixed(1));
              const isCurrent =
                parsedCols === preset.cols &&
                parsedRows === preset.rows &&
                Math.abs(parsedSpacingMm - presetSpMm) < PRESET_MATCH_EPSILON_MM &&
                Math.abs(parsedDiameterMm - presetDiaMm) < PRESET_MATCH_EPSILON_MM;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`btn btn-compact${isCurrent ? ' btn-primary' : ''}`}
                  disabled={inputsDisabled}
                  aria-pressed={isCurrent}
                  onClick={() => {
                    onChangeCols(String(preset.cols));
                    onChangeRows(String(preset.rows));
                    onChangeSpacingMm(String(presetSpMm));
                    onChangeDiameterMm(String(presetDiaMm));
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
            onChange={(e) => onChangePaperSize(e.target.value as CirclesGridPaperSize)}
          >
            <option value="letter">{CIRCLES_GRID_PAPERS.letter.label}</option>
            <option value="a4">{CIRCLES_GRID_PAPERS.a4.label}</option>
          </select>
          <span className="field-hint">Print at 100% scale</span>
        </div>
      </div>

      <div className="grid-2">
        <div className="field-group">
          <label htmlFor={colsId} className="field-label">
            Cols
          </label>
          <span className="field-hint mono">circles per row</span>
          <input
            id={colsId}
            type="number"
            min={MIN_CIRCLES_COLS}
            max={MAX_CIRCLES_COLS}
            step={1}
            className="field-input field-input-mono"
            value={cols}
            disabled={inputsDisabled}
            onChange={(e) => onChangeCols(e.target.value)}
          />
        </div>

        <div className="field-group">
          <label htmlFor={rowsId} className="field-label">
            Rows
          </label>
          <span className="field-hint mono">staggered ({circleCount} circles)</span>
          <input
            id={rowsId}
            type="number"
            min={MIN_CIRCLES_ROWS}
            max={MAX_CIRCLES_ROWS}
            step={1}
            className="field-input field-input-mono"
            value={rows}
            disabled={inputsDisabled}
            onChange={(e) => onChangeRows(e.target.value)}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="field-group">
          <label htmlFor={spacingId} className="field-label">
            Spacing (mm)
          </label>
          <span className="field-hint mono">
            {parsedSpacingM.toFixed(4)} m half-pitch
          </span>
          <input
            id={spacingId}
            type="number"
            min={MIN_CIRCLES_SPACING_MM}
            max={MAX_CIRCLES_SPACING_MM}
            step={CIRCLES_SPACING_STEP_MM}
            className="field-input field-input-mono"
            value={spacingMm}
            disabled={inputsDisabled}
            onChange={(e) => onChangeSpacingMm(e.target.value)}
          />
        </div>

        <div className="field-group">
          <label htmlFor={diameterId} className="field-label">
            Dot Diameter (mm)
          </label>
          <span className="field-hint mono">
            {parsedDiameterM.toFixed(4)} m ({diameterRatio.toFixed(2)}×)
          </span>
          <input
            id={diameterId}
            type="number"
            min={Number(minDiameterMm.toFixed(2))}
            max={Number(maxDiameterMm.toFixed(2))}
            step={CIRCLES_DIAMETER_STEP_MM}
            className="field-input field-input-mono"
            value={diameterMm}
            disabled={inputsDisabled}
            onChange={(e) => onChangeDiameterMm(e.target.value)}
          />
        </div>
      </div>

      {diameterRatioInvalid && (
        <div className="alert-banner alert-banner-warn" role="status">
          <span className="alert-icon">
            <IconAlertTriangle size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">Dot diameter out of spacing bounds</span>
            <p className="alert-detail">
              Dot diameter must be between {minDiameterMm.toFixed(2)} mm and{' '}
              {maxDiameterMm.toFixed(2)} mm ({MIN_CIRCLES_DIAMETER_RATIO}–
              {MAX_CIRCLES_DIAMETER_RATIO}× spacing).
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
              {parsedCols}×{parsedRows} ({circleCount} circles) ·{' '}
              {paperFit.patternWidthMm.toFixed(0)}×{paperFit.patternHeightMm.toFixed(0)} mm (
              {paperFit.orientation})
            </span>
          </div>

          {!paperFit.fitsSelectedPaper && (
            <div className="alert-banner alert-banner-warn" role="status">
              <span className="alert-icon">
                <IconAlertTriangle size={18} />
              </span>
              <div className="alert-body">
                <span className="alert-title">
                  Pattern exceeds {selectedPaperLabel} printable area
                </span>
                <p className="alert-detail">
                  Pattern is {paperFit.patternWidthMm.toFixed(1)}×
                  {paperFit.patternHeightMm.toFixed(1)} mm; max on {selectedPaperLabel} (
                  {paperFit.orientation}) with margins &amp; scale bar is{' '}
                  {paperFit.maxPatternWidthMm.toFixed(1)}×
                  {paperFit.maxPatternHeightMm.toFixed(1)} mm (max spacing{' '}
                  {paperFit.recommendedMaxSpacingMm.toFixed(1)} mm).
                </p>
                <div className="row-wrap" style={{marginBlockStart: '6px'}}>
                  <button
                    type="button"
                    className="btn btn-compact"
                    disabled={inputsDisabled}
                    onClick={() => applyFitToPaper(paperFit.recommendedMaxSpacingMm)}
                  >
                    Fit to Paper ({paperFit.recommendedMaxSpacingMm.toFixed(1)} mm)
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
          onClick={() => printAsymmetricCirclesSvg(svgSpec)}
        >
          <IconPrinter size={15} />
          <span>Print Target</span>
        </button>
        <button
          type="button"
          className="btn btn-compact"
          disabled={!canRenderSvg}
          onClick={() => downloadAsymmetricCirclesSvg(svgSpec)}
        >
          <IconDownload size={15} />
          <span>Download SVG</span>
        </button>
      </div>
    </div>
  );
}
