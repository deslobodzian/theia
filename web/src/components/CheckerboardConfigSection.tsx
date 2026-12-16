import {useId} from 'react';
import {
  MAX_CHECKERBOARD_DIM,
  MAX_CHECKERBOARD_SQUARE_SIZE_M,
  MIN_CHECKERBOARD_DIM,
  MIN_CHECKERBOARD_SQUARE_SIZE_M,
} from '../types';
import {StatusBadge} from './CameraFaultBanners';
import {
  CHECKERBOARD_PAPER_PRESETS,
  CHECKERBOARD_PAPERS,
  downloadCheckerboardSvg,
  MM_PER_M,
  printCheckerboardSvg,
  type CheckerboardPaperFit,
  type CheckerboardPaperSize,
  type CheckerboardSvgSpec,
} from './checkerboardSvg';
import {IconAlertTriangle, IconDownload, IconPrinter} from './Icons';

const MIN_CHECKERBOARD_SQUARE_SIZE_MM = MIN_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
const MAX_CHECKERBOARD_SQUARE_SIZE_MM = MAX_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
const CHECKERBOARD_SQUARE_SIZE_STEP_MM = 0.1;
const PRESET_MATCH_EPSILON_MM = 0.05;

export interface CheckerboardConfigSectionProps {
  cols: string;
  rows: string;
  squareSizeMm: string;
  paperSize: CheckerboardPaperSize;
  parsedCols: number;
  parsedRows: number;
  parsedSquareMm: number;
  parsedSquareM: number;
  paperFit: CheckerboardPaperFit;
  spec: CheckerboardSvgSpec;
  inputsDisabled: boolean;
  onChangeCols: (val: string) => void;
  onChangeRows: (val: string) => void;
  onChangeSquareSizeMm: (val: string) => void;
  onChangePaperSize: (paper: CheckerboardPaperSize) => void;
}

export function CheckerboardConfigSection({
  cols,
  rows,
  squareSizeMm,
  paperSize,
  parsedCols,
  parsedRows,
  parsedSquareMm,
  parsedSquareM,
  paperFit,
  spec,
  inputsDisabled,
  onChangeCols,
  onChangeRows,
  onChangeSquareSizeMm,
  onChangePaperSize,
}: CheckerboardConfigSectionProps) {
  const cbColsId = useId();
  const cbRowsId = useId();
  const cbSquareSizeId = useId();
  const cbPaperSizeId = useId();

  const selectedPaperLabel = CHECKERBOARD_PAPERS[paperSize].label;
  const selectedPaperShort = paperSize === 'letter' ? 'US Letter' : 'A4';

  return (
    <div className="stack-sm">
      <div className="cal-preset-paper-row">
        <div className="field-group">
          <span className="field-label">Normal Paper Presets</span>
          <div className="cal-preset-list">
            {CHECKERBOARD_PAPER_PRESETS.map((preset) => {
              const presetMm = Number((preset.squareSizeM * MM_PER_M).toFixed(1));
              const isCurrent =
                parsedCols === preset.cols &&
                parsedRows === preset.rows &&
                Math.abs(parsedSquareMm - presetMm) < PRESET_MATCH_EPSILON_MM;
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
                    onChangeSquareSizeMm(String(presetMm));
                  }}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="field-group">
          <label htmlFor={cbPaperSizeId} className="field-label">
            Paper Size
          </label>
          <select
            id={cbPaperSizeId}
            className="field-select"
            value={paperSize}
            disabled={inputsDisabled}
            onChange={(e) =>
              onChangePaperSize(e.target.value as CheckerboardPaperSize)
            }
          >
            <option value="letter">{CHECKERBOARD_PAPERS.letter.label}</option>
            <option value="a4">{CHECKERBOARD_PAPERS.a4.label}</option>
          </select>
          <span className="field-hint">Print at 100% scale</span>
        </div>
      </div>

      <div className="grid-2">
        <div className="field-group">
          <label htmlFor={cbColsId} className="field-label">
            Inner Corners (Cols)
          </label>
          <span className="field-hint mono">{paperFit.squaresX} squares wide</span>
          <input
            id={cbColsId}
            type="number"
            min={MIN_CHECKERBOARD_DIM}
            max={MAX_CHECKERBOARD_DIM}
            step={1}
            className="field-input field-input-mono"
            value={cols}
            disabled={inputsDisabled}
            onChange={(e) => onChangeCols(e.target.value)}
          />
        </div>

        <div className="field-group">
          <label htmlFor={cbRowsId} className="field-label">
            Inner Corners (Rows)
          </label>
          <span className="field-hint mono">{paperFit.squaresY} squares tall</span>
          <input
            id={cbRowsId}
            type="number"
            min={MIN_CHECKERBOARD_DIM}
            max={MAX_CHECKERBOARD_DIM}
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
          <label htmlFor={cbSquareSizeId} className="field-label">
            Square Size (mm)
          </label>
          <span className="field-hint mono">
            {parsedSquareM.toFixed(4)} m · {Math.round(paperFit.boardWidthMm)}×
            {Math.round(paperFit.boardHeightMm)} mm
          </span>
        </div>
        <input
          id={cbSquareSizeId}
          type="number"
          min={MIN_CHECKERBOARD_SQUARE_SIZE_MM}
          max={MAX_CHECKERBOARD_SQUARE_SIZE_MM}
          step={CHECKERBOARD_SQUARE_SIZE_STEP_MM}
          className="field-input field-input-mono"
          value={squareSizeMm}
          disabled={inputsDisabled}
          onChange={(e) => onChangeSquareSizeMm(e.target.value)}
        />
      </div>

      <div className="row-wrap">
        {paperFit.fitsBothLetterAndA4 ? (
          <StatusBadge severity="ok" label="Fits US Letter & A4" />
        ) : paperFit.fitsSelectedPaper ? (
          <StatusBadge severity="ok" label={`Fits ${selectedPaperShort}`} />
        ) : (
          <StatusBadge severity="warn" label={`Exceeds ${selectedPaperShort}`} />
        )}
        <span className="field-hint mono">
          {parsedCols}×{parsedRows} inner corners ({paperFit.squaresX}×
          {paperFit.squaresY} squares, {paperFit.innerCorners} corners) ·{' '}
          {paperFit.boardWidthMm.toFixed(0)}×{paperFit.boardHeightMm.toFixed(0)} mm (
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
                onClick={() =>
                  onChangeSquareSizeMm(String(paperFit.recommendedMaxSquareSizeMm))
                }
              >
                Fit to Paper ({paperFit.recommendedMaxSquareSizeMm.toFixed(1)} mm)
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="btn-row-split">
        <button
          type="button"
          className="btn btn-compact"
          onClick={() => printCheckerboardSvg(spec)}
        >
          <IconPrinter size={15} />
          <span>Print Target</span>
        </button>
        <button
          type="button"
          className="btn btn-compact"
          onClick={() => downloadCheckerboardSvg(spec)}
        >
          <IconDownload size={15} />
          <span>Download SVG</span>
        </button>
      </div>
    </div>
  );
}
