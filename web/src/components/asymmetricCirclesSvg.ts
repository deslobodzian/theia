// Pure client-side, zero-CDN printable Asymmetric Circles Grid calibration target generator
// sized for 1:1 physical-millimeter printing on standard US Letter & A4 paper.
// Circle center coordinates match OpenCV CALIB_CB_ASYMMETRIC_GRID and
// vision::DetectAsymmetricCirclesGrid() in core/circles_grid_detector.hpp:
//   x(c, r) = (2 * c + (r % 2)) * spacing,  y(c, r) = r * spacing.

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

export type CirclesGridPaperSize = 'letter' | 'a4';
export type CirclesGridOrientation = 'landscape' | 'portrait';

export interface AsymmetricCirclesSvgSpec {
  /** Number of circles per row (default 4, bounds [3, 15]). */
  cols: number;
  /** Number of staggered rows (default 11, bounds [3, 20]). */
  rows: number;
  /** Half-pitch spacing in meters matching OpenCV CALIB_CB_ASYMMETRIC_GRID (default 0.018 = 18 mm). */
  spacing_m: number;
  /**
   * Physical circle diameter in meters. Defaults to ~0.611 * spacing_m (0.011 m for 0.018 m spacing),
   * bounded strictly to [0.25 * spacing_m, 0.85 * spacing_m].
   */
  diameter_m?: number;
  /** Target home/office paper size for 1:1 printing (defaults to 'letter'). */
  paper_size?: CirclesGridPaperSize;
}

export interface CirclesGridPaperDescriptor {
  readonly id: CirclesGridPaperSize;
  readonly label: string;
  readonly shortMm: number;
  readonly longMm: number;
}

export interface AsymmetricCirclesPreset {
  readonly id: string;
  readonly label: string;
  readonly cols: number;
  readonly rows: number;
  readonly spacing_m: number;
  readonly diameter_m: number;
}

export interface AsymmetricCirclesPaperFit {
  paperSize: CirclesGridPaperSize;
  orientation: CirclesGridOrientation;
  cols: number;
  rows: number;
  circleCount: number;
  spacingMm: number;
  diameterMm: number;
  diameterRatio: number;
  /** Distance between leftmost and rightmost circle centers in millimeters. */
  centerSpanWidthMm: number;
  /** Distance between topmost and bottommost circle centers in millimeters. */
  centerSpanHeightMm: number;
  /** Outer edge-to-edge width of all circles (centerSpanWidthMm + diameterMm). */
  patternWidthMm: number;
  /** Outer edge-to-edge height of all circles (centerSpanHeightMm + diameterMm). */
  patternHeightMm: number;
  pageWidthMm: number;
  pageHeightMm: number;
  printableWidthMm: number;
  printableHeightMm: number;
  maxPatternWidthMm: number;
  maxPatternHeightMm: number;
  fitsSelectedPaper: boolean;
  fitsLetter: boolean;
  fitsA4: boolean;
  fitsBothLetterAndA4: boolean;
  /** Largest spacing (mm, floored to 0.1 mm) at current diameter ratio fitting the selected paper. */
  recommendedMaxSpacingMm: number;
  /** Largest spacing (mm, floored to 0.1 mm) at current diameter ratio fitting both US Letter and A4. */
  recommendedMaxSpacingBothMm: number;
}

export const MM_PER_M = 1000;
const MM_PER_INCH = 25.4;

// Asymmetric circles grid bounds imported from web/src/types.ts (single source of truth
// matching core/circles_grid_detector.hpp & core/calibration_session.hpp).
export {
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
};
export const MIN_CIRCLES_DIAMETER_RATIO = 0.25; // Ensures blobs have sufficient pixel area
export const MAX_CIRCLES_DIAMETER_RATIO = 0.85; // Keeps >= 0.56*spacing diagonal gap (sqrt(2)-0.85)

// Normal-paper default: 4x11 asymmetric grid @ 18 mm spacing, 11 mm diameter (~0.611x)
// -> 126x180 mm center span, 137x191 mm outer pattern; fits BOTH US Letter and A4 portrait.
export const DEFAULT_CIRCLES_DIAMETER_RATIO =
  DEFAULT_CIRCLES_DIAMETER_M / DEFAULT_CIRCLES_SPACING_M;
export const DEFAULT_CIRCLES_PAPER_SIZE: CirclesGridPaperSize = 'letter';

export const DEFAULT_ASYMMETRIC_CIRCLES_SPEC: Readonly<Required<AsymmetricCirclesSvgSpec>> = {
  cols: DEFAULT_CIRCLES_COLS,
  rows: DEFAULT_CIRCLES_ROWS,
  spacing_m: DEFAULT_CIRCLES_SPACING_M,
  diameter_m: DEFAULT_CIRCLES_DIAMETER_M,
  paper_size: DEFAULT_CIRCLES_PAPER_SIZE,
};

// Standard home/office paper dimensions in physical millimeters (ANSI Letter 8.5x11", ISO 216 A4).
export const CIRCLES_GRID_PAPERS: Readonly<
  Record<CirclesGridPaperSize, CirclesGridPaperDescriptor>
> = {
  letter: {
    id: 'letter',
    label: 'US Letter (8.5×11")',
    shortMm: 215.9,
    longMm: 279.4,
  },
  a4: {
    id: 'a4',
    label: 'A4 (210×297 mm)',
    shortMm: 210.0,
    longMm: 297.0,
  },
};

// Ready-to-print normal-paper asymmetric circles presets (all fit both US Letter and A4 portrait).
const LARGE_PRESET_SPACING_M = 0.02; // 20 mm -> 152x212 mm
const LARGE_PRESET_DIAMETER_M = 0.012; // 12 mm (0.60x)
const DENSE_PRESET_COLS = 5;
const DENSE_PRESET_ROWS = 13;
const DENSE_PRESET_SPACING_M = 0.015; // 15 mm -> 144x189 mm (65 circles)
const DENSE_PRESET_DIAMETER_M = 0.009; // 9 mm (0.60x)

export const ASYMMETRIC_CIRCLES_PAPER_PRESETS: readonly AsymmetricCirclesPreset[] = [
  {
    id: 'letter-a4-4x11',
    label: '4×11 · 18 mm (Ø 11 mm) — Letter/A4',
    cols: DEFAULT_CIRCLES_COLS,
    rows: DEFAULT_CIRCLES_ROWS,
    spacing_m: DEFAULT_CIRCLES_SPACING_M,
    diameter_m: DEFAULT_CIRCLES_DIAMETER_M,
  },
  {
    id: 'large-4x11',
    label: '4×11 · 20 mm (Ø 12 mm) — Large',
    cols: DEFAULT_CIRCLES_COLS,
    rows: DEFAULT_CIRCLES_ROWS,
    spacing_m: LARGE_PRESET_SPACING_M,
    diameter_m: LARGE_PRESET_DIAMETER_M,
  },
  {
    id: 'dense-5x13',
    label: '5×13 · 15 mm (Ø 9 mm) — High Density',
    cols: DENSE_PRESET_COLS,
    rows: DENSE_PRESET_ROWS,
    spacing_m: DENSE_PRESET_SPACING_M,
    diameter_m: DENSE_PRESET_DIAMETER_M,
  },
];

// Physical layout constants in millimeters for 1:1 home/office printing.
// Typical laser/inkjet unprintable edge margins are 4.2-6.4 mm; 8 mm provides safe clearance
// and guarantees a generous white quiet surround for outer blob centroid extraction.
export const CIRCLES_PAPER_PRINTER_MARGIN_MM = 8.0;
export const CIRCLES_QUIET_GAP_MM = 10.0; // Clean white quiet band separating bottom blobs from scale bar
export const CIRCLES_FOOTER_HEIGHT_MM = 16.0; // Verification ruler bar + metadata + 1:1 print note
const FOOTER_INSET_EXTRA_MM = 2.0; // Additional horizontal inset inside printer margin for footer text
const FIT_TOLERANCE_MM = 1e-6; // IEEE-754 rounding guard when comparing exact millimeter dimensions
const RATIO_TOLERANCE = 1e-9; // IEEE-754 guard on diameter ratio boundary checks
const RECOMMENDED_SPACING_QUANTUM_MM = 0.1; // Floor recommended max spacing to 0.1 mm increments

// Scale verification bar geometry in millimeters.
const LONG_SCALE_BAR_MM = 100;
const SHORT_SCALE_BAR_MM = 50;
const MIN_WIDTH_FOR_LONG_SCALE_BAR_MM = 140; // 100 mm bar + right-hand scale-check label
const SCALE_BAR_TICK_STEP_MM = 10;
const SCALE_BAR_MAJOR_TICK_MM = 50;
const SCALE_BAR_Y_OFFSET_MM = 1.0;
const SCALE_BAR_STROKE_MM = 0.55;
const SCALE_BAR_TICK_STROKE_MM = 0.35;
const SCALE_BAR_MAJOR_TICK_HEIGHT_MM = 3.6;
const SCALE_BAR_MINOR_TICK_HEIGHT_MM = 2.2;
const SCALE_BAR_TICK_LABEL_OFFSET_MM = 6.2;
const SCALE_BAR_TICK_FONT_MM = 2.1;
const SCALE_BAR_LABEL_GAP_MM = 6.0;
const SCALE_BAR_LABEL_OFFSET_MM = 3.2;
const SCALE_BAR_LABEL_FONT_MM = 2.7;
const FOOTER_META_Y_OFFSET_MM = 11.2;
const FOOTER_META_FONT_MM = 2.6;
const FOOTER_NOTE_Y_OFFSET_MM = 15.0;
const FOOTER_NOTE_FONT_MM = 2.3;
const COORD_PRECISION_DIGITS = 3;

interface ValidatedCirclesSpec {
  cols: number;
  rows: number;
  spacingM: number;
  spacingMm: number;
  diameterM: number;
  diameterMm: number;
  diameterRatio: number;
  paperSize: CirclesGridPaperSize;
}

function fmtMm(value: number): string {
  return Number(value.toFixed(COORD_PRECISION_DIGITS)).toString();
}

export function escapeXml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function validateCirclesSpec(
  spec: AsymmetricCirclesSvgSpec,
  paperOverride?: CirclesGridPaperSize,
): ValidatedCirclesSpec {
  if (!Number.isInteger(spec.cols) || spec.cols < MIN_CIRCLES_COLS || spec.cols > MAX_CIRCLES_COLS) {
    throw new Error(
      `Asymmetric circles cols must be an integer in [${MIN_CIRCLES_COLS}, ${MAX_CIRCLES_COLS}]; got ${String(spec.cols)}.`,
    );
  }
  if (!Number.isInteger(spec.rows) || spec.rows < MIN_CIRCLES_ROWS || spec.rows > MAX_CIRCLES_ROWS) {
    throw new Error(
      `Asymmetric circles rows must be an integer in [${MIN_CIRCLES_ROWS}, ${MAX_CIRCLES_ROWS}]; got ${String(spec.rows)}.`,
    );
  }
  if (
    typeof spec.spacing_m !== 'number' ||
    !Number.isFinite(spec.spacing_m) ||
    spec.spacing_m < MIN_CIRCLES_SPACING_M ||
    spec.spacing_m > MAX_CIRCLES_SPACING_M
  ) {
    throw new Error(
      `Asymmetric circles spacing_m must be finite and in [${MIN_CIRCLES_SPACING_M}, ${MAX_CIRCLES_SPACING_M}] m; got ${String(spec.spacing_m)}.`,
    );
  }

  const diameterM =
    spec.diameter_m === undefined
      ? spec.spacing_m * DEFAULT_CIRCLES_DIAMETER_RATIO
      : spec.diameter_m;
  if (typeof diameterM !== 'number' || !Number.isFinite(diameterM)) {
    throw new Error(`Asymmetric circles diameter_m must be finite; got ${String(diameterM)}.`);
  }

  const minDiameterM = spec.spacing_m * MIN_CIRCLES_DIAMETER_RATIO;
  const maxDiameterM = spec.spacing_m * MAX_CIRCLES_DIAMETER_RATIO;
  if (
    diameterM < minDiameterM - RATIO_TOLERANCE ||
    diameterM > maxDiameterM + RATIO_TOLERANCE
  ) {
    throw new Error(
      `Asymmetric circles diameter_m must be within [${MIN_CIRCLES_DIAMETER_RATIO}, ${MAX_CIRCLES_DIAMETER_RATIO}] × spacing_m (${(minDiameterM * MM_PER_M).toFixed(2)}–${(maxDiameterM * MM_PER_M).toFixed(2)} mm); got ${(diameterM * MM_PER_M).toFixed(2)} mm.`,
    );
  }

  const paperSize = paperOverride ?? spec.paper_size ?? DEFAULT_CIRCLES_PAPER_SIZE;
  if (paperSize !== 'letter' && paperSize !== 'a4') {
    throw new Error(
      `Unsupported paper_size "${String(paperSize)}"; expected 'letter' or 'a4'.`,
    );
  }

  const spacingMm = spec.spacing_m * MM_PER_M;
  const diameterMm = diameterM * MM_PER_M;

  return {
    cols: spec.cols,
    rows: spec.rows,
    spacingM: spec.spacing_m,
    spacingMm,
    diameterM,
    diameterMm,
    diameterRatio: diameterM / spec.spacing_m,
    paperSize,
  };
}

function selectOrientation(patternWidthMm: number, patternHeightMm: number): CirclesGridOrientation {
  // Compare physical outer pattern dimensions rather than raw cols/rows because
  // horizontal stride is 2*spacing while vertical stride is 1*spacing.
  return patternWidthMm > patternHeightMm ? 'landscape' : 'portrait';
}

function paperBoxFor(
  paperSize: CirclesGridPaperSize,
  orientation: CirclesGridOrientation,
): {
  pageWidthMm: number;
  pageHeightMm: number;
  printableWidthMm: number;
  printableHeightMm: number;
  maxPatternWidthMm: number;
  maxPatternHeightMm: number;
} {
  const dims = CIRCLES_GRID_PAPERS[paperSize];
  const pageWidthMm = orientation === 'landscape' ? dims.longMm : dims.shortMm;
  const pageHeightMm = orientation === 'landscape' ? dims.shortMm : dims.longMm;
  const printableWidthMm = pageWidthMm - CIRCLES_PAPER_PRINTER_MARGIN_MM * 2;
  const printableHeightMm = pageHeightMm - CIRCLES_PAPER_PRINTER_MARGIN_MM * 2;
  const maxPatternWidthMm = printableWidthMm;
  const maxPatternHeightMm =
    printableHeightMm - CIRCLES_QUIET_GAP_MM - CIRCLES_FOOTER_HEIGHT_MM;
  return {
    pageWidthMm,
    pageHeightMm,
    printableWidthMm,
    printableHeightMm,
    maxPatternWidthMm,
    maxPatternHeightMm,
  };
}

function floorRecommendedSpacingMm(rawMm: number): number {
  const minMm = MIN_CIRCLES_SPACING_M * MM_PER_M;
  const maxMm = MAX_CIRCLES_SPACING_M * MM_PER_M;
  const floored =
    Math.floor((rawMm + FIT_TOLERANCE_MM) / RECOMMENDED_SPACING_QUANTUM_MM) *
    RECOMMENDED_SPACING_QUANTUM_MM;
  return Number(Math.max(minMm, Math.min(maxMm, floored)).toFixed(1));
}

/**
 * Computes the physical center-to-center coordinates of circle (col, row) relative to
 * circle (0, 0) in millimeters, matching OpenCV CALIB_CB_ASYMMETRIC_GRID:
 *   xMm = (2 * col + (row % 2)) * spacingMm, yMm = row * spacingMm.
 */
export function asymmetricCircleCenterOffsetMm(
  col: number,
  row: number,
  spacingMm: number,
): {xMm: number; yMm: number} {
  return {
    xMm: (2 * col + (row % 2)) * spacingMm,
    yMm: row * spacingMm,
  };
}

/**
 * Evaluates physical asymmetric circles grid dimensions against standard US Letter and A4
 * printable bounds, automatically choosing portrait or landscape orientation from outer dimensions.
 */
export function checkAsymmetricCirclesPaperFit(
  spec: AsymmetricCirclesSvgSpec,
  paperSize?: CirclesGridPaperSize,
): AsymmetricCirclesPaperFit {
  const v = validateCirclesSpec(spec, paperSize);
  const horizontalSteps = 2 * (v.cols - 1) + (v.rows > 1 ? 1 : 0);
  const verticalSteps = v.rows - 1;
  const centerSpanWidthMm = horizontalSteps * v.spacingMm;
  const centerSpanHeightMm = verticalSteps * v.spacingMm;
  const patternWidthMm = centerSpanWidthMm + v.diameterMm;
  const patternHeightMm = centerSpanHeightMm + v.diameterMm;

  const orientation = selectOrientation(patternWidthMm, patternHeightMm);
  const selectedBox = paperBoxFor(v.paperSize, orientation);
  const letterBox = paperBoxFor('letter', orientation);
  const a4Box = paperBoxFor('a4', orientation);

  const fitsBox = (box: ReturnType<typeof paperBoxFor>): boolean =>
    patternWidthMm <= box.maxPatternWidthMm + FIT_TOLERANCE_MM &&
    patternHeightMm <= box.maxPatternHeightMm + FIT_TOLERANCE_MM;

  const fitsSelectedPaper = fitsBox(selectedBox);
  const fitsLetter = fitsBox(letterBox);
  const fitsA4 = fitsBox(a4Box);

  const widthFactor = horizontalSteps + v.diameterRatio;
  const heightFactor = verticalSteps + v.diameterRatio;
  const maxSpacingSelectedRaw = Math.min(
    selectedBox.maxPatternWidthMm / widthFactor,
    selectedBox.maxPatternHeightMm / heightFactor,
  );
  const maxSpacingBothRaw = Math.min(
    letterBox.maxPatternWidthMm / widthFactor,
    letterBox.maxPatternHeightMm / heightFactor,
    a4Box.maxPatternWidthMm / widthFactor,
    a4Box.maxPatternHeightMm / heightFactor,
  );

  return {
    paperSize: v.paperSize,
    orientation,
    cols: v.cols,
    rows: v.rows,
    circleCount: v.cols * v.rows,
    spacingMm: v.spacingMm,
    diameterMm: v.diameterMm,
    diameterRatio: v.diameterRatio,
    centerSpanWidthMm,
    centerSpanHeightMm,
    patternWidthMm,
    patternHeightMm,
    pageWidthMm: selectedBox.pageWidthMm,
    pageHeightMm: selectedBox.pageHeightMm,
    printableWidthMm: selectedBox.printableWidthMm,
    printableHeightMm: selectedBox.printableHeightMm,
    maxPatternWidthMm: selectedBox.maxPatternWidthMm,
    maxPatternHeightMm: selectedBox.maxPatternHeightMm,
    fitsSelectedPaper,
    fitsLetter,
    fitsA4,
    fitsBothLetterAndA4: fitsLetter && fitsA4,
    recommendedMaxSpacingMm: floorRecommendedSpacingMm(maxSpacingSelectedRaw),
    recommendedMaxSpacingBothMm: floorRecommendedSpacingMm(maxSpacingBothRaw),
  };
}

function computeSvgCanvasDimensions(fit: AsymmetricCirclesPaperFit): {
  svgWidthMm: number;
  svgHeightMm: number;
} {
  const requiredWidthMm = fit.patternWidthMm + CIRCLES_PAPER_PRINTER_MARGIN_MM * 2;
  const requiredHeightMm =
    fit.patternHeightMm +
    CIRCLES_PAPER_PRINTER_MARGIN_MM * 2 +
    CIRCLES_QUIET_GAP_MM +
    CIRCLES_FOOTER_HEIGHT_MM;
  return {
    svgWidthMm: fit.fitsSelectedPaper
      ? fit.pageWidthMm
      : Math.max(fit.pageWidthMm, requiredWidthMm),
    svgHeightMm: fit.fitsSelectedPaper
      ? fit.pageHeightMm
      : Math.max(fit.pageHeightMm, requiredHeightMm),
  };
}

/**
 * Generates an exact 1:1 physical-millimeter printable SVG Asymmetric Circles Grid matching
 * OpenCV CALIB_CB_ASYMMETRIC_GRID: circle (c, r) centered at ((2*c + r%2)*spacing, r*spacing).
 */
export function generateAsymmetricCirclesSvg(spec: AsymmetricCirclesSvgSpec): string {
  const v = validateCirclesSpec(spec);
  const fit = checkAsymmetricCirclesPaperFit(spec, v.paperSize);
  const {svgWidthMm, svgHeightMm} = computeSvgCanvasDimensions(fit);

  const contentHeightMm =
    fit.patternHeightMm + CIRCLES_QUIET_GAP_MM + CIRCLES_FOOTER_HEIGHT_MM;
  const patternLeftX = (svgWidthMm - fit.patternWidthMm) * 0.5;
  const patternTopY = (svgHeightMm - contentHeightMm) * 0.5;
  const radiusMm = v.diameterMm * 0.5;
  const originCenterX = patternLeftX + radiusMm;
  const originCenterY = patternTopY + radiusMm;

  const circles: string[] = [];
  for (let r = 0; r < v.rows; r++) {
    for (let c = 0; c < v.cols; c++) {
      const offset = asymmetricCircleCenterOffsetMm(c, r, v.spacingMm);
      const cx = originCenterX + offset.xMm;
      const cy = originCenterY + offset.yMm;
      circles.push(
        `<circle data-col="${c}" data-row="${r}" cx="${fmtMm(cx)}" cy="${fmtMm(cy)}" r="${fmtMm(radiusMm)}" fill="#000000"/>`,
      );
    }
  }

  const footerTopY = patternTopY + fit.patternHeightMm + CIRCLES_QUIET_GAP_MM;
  const footerLeftX = CIRCLES_PAPER_PRINTER_MARGIN_MM + FOOTER_INSET_EXTRA_MM;
  const availableFooterWidthMm = svgWidthMm - footerLeftX * 2;
  const barLenMm =
    availableFooterWidthMm >= MIN_WIDTH_FOR_LONG_SCALE_BAR_MM
      ? LONG_SCALE_BAR_MM
      : SHORT_SCALE_BAR_MM;
  const barX = footerLeftX;
  const barY = footerTopY + SCALE_BAR_Y_OFFSET_MM;

  const ticks: string[] = [];
  const tickLabels: string[] = [];
  for (let mm = 0; mm <= barLenMm; mm += SCALE_BAR_TICK_STEP_MM) {
    const isMajor = mm % SCALE_BAR_MAJOR_TICK_MM === 0;
    const tickH = isMajor ? SCALE_BAR_MAJOR_TICK_HEIGHT_MM : SCALE_BAR_MINOR_TICK_HEIGHT_MM;
    const tx = barX + mm;
    ticks.push(
      `<line x1="${fmtMm(tx)}" y1="${fmtMm(barY)}" x2="${fmtMm(tx)}" y2="${fmtMm(barY + tickH)}" stroke="#11161D" stroke-width="${fmtMm(SCALE_BAR_TICK_STROKE_MM)}"/>`,
    );
    const anchor = mm === 0 ? 'start' : 'middle';
    tickLabels.push(
      `<text x="${fmtMm(tx)}" y="${fmtMm(barY + SCALE_BAR_TICK_LABEL_OFFSET_MM)}" text-anchor="${anchor}" font-family="ui-monospace, Menlo, monospace" font-size="${fmtMm(SCALE_BAR_TICK_FONT_MM)}" fill="#11161D">${escapeXml(String(mm))}</text>`,
    );
  }

  const spacingMmText = Number(v.spacingMm.toFixed(2)).toString();
  const diameterMmText = Number(v.diameterMm.toFixed(2)).toString();
  const metadataText = `Theia Asymmetric Circles · ${v.cols}×${v.rows} (${fit.circleCount} circles) · ${spacingMmText} mm pitch · Ø ${diameterMmText} mm`;
  const scaleCheckText = `${barLenMm} mm (${(barLenMm / MM_PER_INCH).toFixed(2)} in) SCALE CHECK`;
  const printNoteText = `Print at 100% / Actual Size (disable Fit to Page). Measure the ${barLenMm} mm bar with a ruler & mount flat on rigid backing.`;

  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${fmtMm(svgWidthMm)}mm" height="${fmtMm(svgHeightMm)}mm" viewBox="0 0 ${fmtMm(svgWidthMm)} ${fmtMm(svgHeightMm)}">`,
    `<title>${escapeXml(metadataText)}</title>`,
    `<rect x="0" y="0" width="${fmtMm(svgWidthMm)}" height="${fmtMm(svgHeightMm)}" fill="#FFFFFF"/>`,
    `<g data-circles-grid="${v.cols}x${v.rows}" data-circle-count="${fit.circleCount}" data-spacing-mm="${fmtMm(v.spacingMm)}" data-diameter-mm="${fmtMm(v.diameterMm)}">`,
    circles.join('\n'),
    `</g>`,
    `<!-- Verification scale bar (${barLenMm} mm) & 1:1 print instructions -->`,
    `<g data-scale-bar-mm="${barLenMm}">`,
    `<line x1="${fmtMm(barX)}" y1="${fmtMm(barY)}" x2="${fmtMm(barX + barLenMm)}" y2="${fmtMm(barY)}" stroke="#11161D" stroke-width="${fmtMm(SCALE_BAR_STROKE_MM)}"/>`,
    ticks.join(''),
    tickLabels.join(''),
    `<text x="${fmtMm(barX + barLenMm + SCALE_BAR_LABEL_GAP_MM)}" y="${fmtMm(barY + SCALE_BAR_LABEL_OFFSET_MM)}" font-family="ui-monospace, Menlo, monospace" font-size="${fmtMm(SCALE_BAR_LABEL_FONT_MM)}" font-weight="700" fill="#11161D">${escapeXml(scaleCheckText)}</text>`,
    `</g>`,
    `<text x="${fmtMm(footerLeftX)}" y="${fmtMm(footerTopY + FOOTER_META_Y_OFFSET_MM)}" font-family="system-ui, -apple-system, sans-serif" font-size="${fmtMm(FOOTER_META_FONT_MM)}" font-weight="700" fill="#11161D">${escapeXml(metadataText)}</text>`,
    `<text x="${fmtMm(footerLeftX)}" y="${fmtMm(footerTopY + FOOTER_NOTE_Y_OFFSET_MM)}" font-family="system-ui, -apple-system, sans-serif" font-size="${fmtMm(FOOTER_NOTE_FONT_MM)}" fill="#4B5563">${escapeXml(printNoteText)}</text>`,
    `</svg>`,
  ].join('\n');
}

/**
 * Builds the standalone offline print HTML document with exact @page size/orientation
 * and zero page margin so printing at 100% / Actual Size stays strictly 1:1 on one sheet.
 */
export function buildAsymmetricCirclesPrintHtml(spec: AsymmetricCirclesSvgSpec): string {
  const v = validateCirclesSpec(spec);
  const fit = checkAsymmetricCirclesPaperFit(spec, v.paperSize);
  const {svgWidthMm, svgHeightMm} = computeSvgCanvasDimensions(fit);
  const svg = generateAsymmetricCirclesSvg(spec);
  const pageSizeRule = fit.fitsSelectedPaper
    ? `${fit.paperSize} ${fit.orientation}`
    : `${fmtMm(svgWidthMm)}mm ${fmtMm(svgHeightMm)}mm`;
  const title = `Print Asymmetric Circles ${v.cols}×${v.rows} (${Number(v.spacingMm.toFixed(1))} mm)`;
  const singlePageLockCss = fit.fitsSelectedPaper
    ? `width:${fmtMm(svgWidthMm)}mm;height:${fmtMm(svgHeightMm)}mm;overflow:hidden;`
    : '';

  return (
    `<!doctype html><html lang="en"><head><meta charset="utf-8"/>` +
    `<title>${escapeXml(title)}</title>` +
    `<style>` +
    `@page { size: ${pageSizeRule}; margin: 0; }` +
    `html,body{margin:0;padding:0;background:#ffffff;${singlePageLockCss}}` +
    `svg{display:block;margin:0;page-break-inside:avoid;break-inside:avoid;}` +
    `</style>` +
    `</head><body>${svg}` +
    `<script>window.onload=function(){window.focus();window.print();};</script>` +
    `</body></html>`
  );
}

export function downloadAsymmetricCirclesSvg(spec: AsymmetricCirclesSvgSpec): void {
  const v = validateCirclesSpec(spec);
  const svg = generateAsymmetricCirclesSvg(spec);
  const blob = new Blob([svg], {type: 'image/svg+xml;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const spMmLabel = Number(v.spacingMm.toFixed(1)).toString();
  const diaMmLabel = Number(v.diameterMm.toFixed(1)).toString();
  a.href = url;
  a.download = `theia-asymmetric-circles-${v.cols}x${v.rows}-${spMmLabel}mm-d${diaMmLabel}mm-${v.paperSize}.svg`;
  a.click();
  URL.revokeObjectURL(url);
}

export function printAsymmetricCirclesSvg(spec: AsymmetricCirclesSvgSpec): boolean {
  const html = buildAsymmetricCirclesPrintHtml(spec);
  // Omit 'noopener,noreferrer' in windowFeatures because HTML Living Standard forces
  // window.open(..., 'noopener') to return null; sever opener explicitly after writing HTML.
  const win = window.open('', '_blank');
  if (!win) {
    downloadAsymmetricCirclesSvg(spec);
    return false;
  }
  win.document.open();
  win.document.write(html);
  win.document.close();
  win.opener = null;
  return true;
}
