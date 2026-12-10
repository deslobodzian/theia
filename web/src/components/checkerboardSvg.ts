// Pure client-side, zero-CDN printable checkerboard calibration target generator
// sized for 1:1 physical-millimeter printing on standard US Letter & A4 paper.
// Corner count & physical dimensions match vision::CalibrationBoardSpec::MakeCheckerboard()
// in core/calibration_session.hpp.

import {
  DEFAULT_CHECKERBOARD_COLS,
  DEFAULT_CHECKERBOARD_ROWS,
  DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
  MAX_CHECKERBOARD_DIM,
  MAX_CHECKERBOARD_SQUARE_SIZE_M,
  MIN_CHECKERBOARD_DIM,
  MIN_CHECKERBOARD_SQUARE_SIZE_M,
} from '../types';

export type CheckerboardPaperSize = 'letter' | 'a4';
export type CheckerboardOrientation = 'landscape' | 'portrait';

export interface CheckerboardSvgSpec {
  /** Number of inner corners along the horizontal axis (squaresX = cols + 1). */
  cols: number;
  /** Number of inner corners along the vertical axis (squaresY = rows + 1). */
  rows: number;
  /** Physical width/height of a single checkerboard square in meters. */
  square_size_m: number;
  /** Target home/office paper size for 1:1 printing (defaults to 'letter'). */
  paper?: CheckerboardPaperSize;
}

export interface CheckerboardPaperDescriptor {
  readonly id: CheckerboardPaperSize;
  readonly label: string;
  readonly shortMm: number;
  readonly longMm: number;
}

export interface CheckerboardPreset {
  readonly id: string;
  readonly label: string;
  readonly cols: number;
  readonly rows: number;
  readonly squareSizeM: number;
}

export interface CheckerboardPaperFit {
  paper: CheckerboardPaperSize;
  orientation: CheckerboardOrientation;
  squaresX: number;
  squaresY: number;
  innerCorners: number;
  squareSizeMm: number;
  boardWidthMm: number;
  boardHeightMm: number;
  pageWidthMm: number;
  pageHeightMm: number;
  printableWidthMm: number;
  printableHeightMm: number;
  maxBoardWidthMm: number;
  maxBoardHeightMm: number;
  fitsSelectedPaper: boolean;
  fitsLetter: boolean;
  fitsA4: boolean;
  fitsBothLetterAndA4: boolean;
  /** Largest square size (mm, floored to 0.1 mm) that fits cleanly on the selected paper. */
  recommendedMaxSquareSizeMm: number;
  /** Largest square size (mm, floored to 0.1 mm) that fits cleanly on both US Letter and A4. */
  recommendedMaxSquareSizeBothMm: number;
}

export const MM_PER_M = 1000;
const MM_PER_INCH = 25.4;

// Standard home/office paper dimensions in physical millimeters (ANSI Letter 8.5x11", ISO 216 A4).
export const CHECKERBOARD_PAPERS: Readonly<
  Record<CheckerboardPaperSize, CheckerboardPaperDescriptor>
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

// Ready-to-print normal-paper checkerboard presets (both fit US Letter and A4 landscape).
const COMPACT_PRESET_COLS = 8;
const COMPACT_PRESET_ROWS = 5;
const COMPACT_PRESET_SQUARE_SIZE_M = 0.025; // 25 mm -> 225x150 mm (9x6 squares)

export const CHECKERBOARD_PAPER_PRESETS: readonly CheckerboardPreset[] = [
  {
    id: 'letter-a4-9x6',
    label: '9×6 · 24 mm — Letter/A4',
    cols: DEFAULT_CHECKERBOARD_COLS,
    rows: DEFAULT_CHECKERBOARD_ROWS,
    squareSizeM: DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
  },
  {
    id: 'compact-8x5',
    label: '8×5 · 25 mm — Compact',
    cols: COMPACT_PRESET_COLS,
    rows: COMPACT_PRESET_ROWS,
    squareSizeM: COMPACT_PRESET_SQUARE_SIZE_M,
  },
];

// Physical layout constants in millimeters for 1:1 home/office printing.
// Typical laser/inkjet unprintable edge margins are 4.2-6.4 mm; 8 mm provides safe clearance
// and guarantees a crisp pure-white quiet border around every outer black square.
export const PAPER_PRINTER_MARGIN_MM = 8.0;
export const CHECKERBOARD_QUIET_GAP_MM = 6.0; // White quiet band between checkerboard bottom and ruler
export const CHECKERBOARD_FOOTER_HEIGHT_MM = 16.0; // Verification ruler bar + metadata + print note
const FOOTER_INSET_EXTRA_MM = 2.0; // Additional horizontal inset inside printer margin for footer text
const FIT_TOLERANCE_MM = 1e-6; // IEEE-754 rounding guard when comparing exact millimeter dimensions
const RECOMMENDED_SQUARE_QUANTUM_MM = 0.1; // Floor recommended max square size to 0.1 mm increments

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
const SCALE_BAR_LABEL_FONT_MM = 2.8;
const FOOTER_META_Y_OFFSET_MM = 11.2;
const FOOTER_META_FONT_MM = 2.8;
const FOOTER_NOTE_Y_OFFSET_MM = 15.0;
const FOOTER_NOTE_FONT_MM = 2.5;
const COORD_PRECISION_DIGITS = 3;

interface ValidatedCheckerboardSpec {
  cols: number;
  rows: number;
  squareSizeM: number;
  squareSizeMm: number;
  paper: CheckerboardPaperSize;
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

function validateCheckerboardSpec(
  spec: CheckerboardSvgSpec,
  paperOverride?: CheckerboardPaperSize,
): ValidatedCheckerboardSpec {
  if (!Number.isInteger(spec.cols) || spec.cols < MIN_CHECKERBOARD_DIM || spec.cols > MAX_CHECKERBOARD_DIM) {
    throw new Error(
      `Checkerboard cols must be an integer in [${MIN_CHECKERBOARD_DIM}, ${MAX_CHECKERBOARD_DIM}]; got ${String(spec.cols)}.`,
    );
  }
  if (!Number.isInteger(spec.rows) || spec.rows < MIN_CHECKERBOARD_DIM || spec.rows > MAX_CHECKERBOARD_DIM) {
    throw new Error(
      `Checkerboard rows must be an integer in [${MIN_CHECKERBOARD_DIM}, ${MAX_CHECKERBOARD_DIM}]; got ${String(spec.rows)}.`,
    );
  }
  if (
    typeof spec.square_size_m !== 'number' ||
    !Number.isFinite(spec.square_size_m) ||
    spec.square_size_m < MIN_CHECKERBOARD_SQUARE_SIZE_M ||
    spec.square_size_m > MAX_CHECKERBOARD_SQUARE_SIZE_M
  ) {
    throw new Error(
      `Checkerboard square_size_m must be finite and in [${MIN_CHECKERBOARD_SQUARE_SIZE_M}, ${MAX_CHECKERBOARD_SQUARE_SIZE_M}] m; got ${String(spec.square_size_m)}.`,
    );
  }
  const paper = paperOverride ?? spec.paper ?? 'letter';
  if (paper !== 'letter' && paper !== 'a4') {
    throw new Error(`Unsupported paper size "${String(paper)}"; expected 'letter' or 'a4'.`);
  }
  return {
    cols: spec.cols,
    rows: spec.rows,
    squareSizeM: spec.square_size_m,
    squareSizeMm: spec.square_size_m * MM_PER_M,
    paper,
  };
}

function selectOrientation(squaresX: number, squaresY: number): CheckerboardOrientation {
  // Landscape when wider than tall; portrait when taller than wide or square
  // (since the verification footer consumes vertical height, portrait maximizes square size for square boards).
  return squaresX > squaresY ? 'landscape' : 'portrait';
}

function paperBoxFor(
  paper: CheckerboardPaperSize,
  orientation: CheckerboardOrientation,
): {
  pageWidthMm: number;
  pageHeightMm: number;
  printableWidthMm: number;
  printableHeightMm: number;
  maxBoardWidthMm: number;
  maxBoardHeightMm: number;
} {
  const dims = CHECKERBOARD_PAPERS[paper];
  const pageWidthMm = orientation === 'landscape' ? dims.longMm : dims.shortMm;
  const pageHeightMm = orientation === 'landscape' ? dims.shortMm : dims.longMm;
  const printableWidthMm = pageWidthMm - PAPER_PRINTER_MARGIN_MM * 2;
  const printableHeightMm = pageHeightMm - PAPER_PRINTER_MARGIN_MM * 2;
  const maxBoardWidthMm = printableWidthMm;
  const maxBoardHeightMm =
    printableHeightMm - CHECKERBOARD_QUIET_GAP_MM - CHECKERBOARD_FOOTER_HEIGHT_MM;
  return {
    pageWidthMm,
    pageHeightMm,
    printableWidthMm,
    printableHeightMm,
    maxBoardWidthMm,
    maxBoardHeightMm,
  };
}

function floorRecommendedSquareMm(rawMm: number): number {
  const minMm = MIN_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
  const maxMm = MAX_CHECKERBOARD_SQUARE_SIZE_M * MM_PER_M;
  const floored =
    Math.floor((rawMm + FIT_TOLERANCE_MM) / RECOMMENDED_SQUARE_QUANTUM_MM) *
    RECOMMENDED_SQUARE_QUANTUM_MM;
  return Number(Math.max(minMm, Math.min(maxMm, floored)).toFixed(1));
}

/**
 * Evaluates physical board dimensions against standard US Letter and A4 printable bounds,
 * automatically choosing landscape or portrait orientation to match board aspect ratio.
 */
export function checkCheckerboardPaperFit(
  spec: CheckerboardSvgSpec,
  paper?: CheckerboardPaperSize,
): CheckerboardPaperFit {
  const v = validateCheckerboardSpec(spec, paper);
  const squaresX = v.cols + 1;
  const squaresY = v.rows + 1;
  const orientation = selectOrientation(squaresX, squaresY);
  const boardWidthMm = squaresX * v.squareSizeMm;
  const boardHeightMm = squaresY * v.squareSizeMm;

  const selectedBox = paperBoxFor(v.paper, orientation);
  const letterBox = paperBoxFor('letter', orientation);
  const a4Box = paperBoxFor('a4', orientation);

  const fitsBox = (box: ReturnType<typeof paperBoxFor>): boolean =>
    boardWidthMm <= box.maxBoardWidthMm + FIT_TOLERANCE_MM &&
    boardHeightMm <= box.maxBoardHeightMm + FIT_TOLERANCE_MM;

  const fitsSelectedPaper = fitsBox(selectedBox);
  const fitsLetter = fitsBox(letterBox);
  const fitsA4 = fitsBox(a4Box);

  const maxSqSelectedRaw = Math.min(
    selectedBox.maxBoardWidthMm / squaresX,
    selectedBox.maxBoardHeightMm / squaresY,
  );
  const maxSqBothRaw = Math.min(
    letterBox.maxBoardWidthMm / squaresX,
    letterBox.maxBoardHeightMm / squaresY,
    a4Box.maxBoardWidthMm / squaresX,
    a4Box.maxBoardHeightMm / squaresY,
  );

  return {
    paper: v.paper,
    orientation,
    squaresX,
    squaresY,
    innerCorners: v.cols * v.rows,
    squareSizeMm: v.squareSizeMm,
    boardWidthMm,
    boardHeightMm,
    pageWidthMm: selectedBox.pageWidthMm,
    pageHeightMm: selectedBox.pageHeightMm,
    printableWidthMm: selectedBox.printableWidthMm,
    printableHeightMm: selectedBox.printableHeightMm,
    maxBoardWidthMm: selectedBox.maxBoardWidthMm,
    maxBoardHeightMm: selectedBox.maxBoardHeightMm,
    fitsSelectedPaper,
    fitsLetter,
    fitsA4,
    fitsBothLetterAndA4: fitsLetter && fitsA4,
    recommendedMaxSquareSizeMm: floorRecommendedSquareMm(maxSqSelectedRaw),
    recommendedMaxSquareSizeBothMm: floorRecommendedSquareMm(maxSqBothRaw),
  };
}

function computeSvgCanvasDimensions(fit: CheckerboardPaperFit): {
  svgWidthMm: number;
  svgHeightMm: number;
} {
  const requiredWidthMm = fit.boardWidthMm + PAPER_PRINTER_MARGIN_MM * 2;
  const requiredHeightMm =
    fit.boardHeightMm +
    PAPER_PRINTER_MARGIN_MM * 2 +
    CHECKERBOARD_QUIET_GAP_MM +
    CHECKERBOARD_FOOTER_HEIGHT_MM;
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
 * Generates an exact 1:1 physical-millimeter printable SVG checkerboard target.
 * Black squares are drawn with zero corner overlap so X-junction vertices are geometrically exact.
 */
export function generateCheckerboardSvg(spec: CheckerboardSvgSpec): string {
  const v = validateCheckerboardSpec(spec);
  const fit = checkCheckerboardPaperFit(spec, v.paper);
  const {svgWidthMm, svgHeightMm} = computeSvgCanvasDimensions(fit);

  const contentHeightMm =
    fit.boardHeightMm + CHECKERBOARD_QUIET_GAP_MM + CHECKERBOARD_FOOTER_HEIGHT_MM;
  const boardX = (svgWidthMm - fit.boardWidthMm) * 0.5;
  const boardY = (svgHeightMm - contentHeightMm) * 0.5;

  // Draw black squares only (white squares come from the crisp #FFFFFF page background),
  // with exact non-overlapping coordinates so every interior X-junction vertex is exact.
  const squareRects: string[] = [];
  for (let r = 0; r < fit.squaresY; r++) {
    for (let c = 0; c < fit.squaresX; c++) {
      if ((r + c) % 2 === 0) {
        const x = boardX + c * fit.squareSizeMm;
        const y = boardY + r * fit.squareSizeMm;
        squareRects.push(
          `<rect x="${fmtMm(x)}" y="${fmtMm(y)}" width="${fmtMm(fit.squareSizeMm)}" height="${fmtMm(fit.squareSizeMm)}" fill="#000000"/>`,
        );
      }
    }
  }

  const footerTopY = boardY + fit.boardHeightMm + CHECKERBOARD_QUIET_GAP_MM;
  const footerLeftX = PAPER_PRINTER_MARGIN_MM + FOOTER_INSET_EXTRA_MM;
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
    const labelText = String(mm);
    const anchor = mm === 0 ? 'start' : 'middle';
    tickLabels.push(
      `<text x="${fmtMm(tx)}" y="${fmtMm(barY + SCALE_BAR_TICK_LABEL_OFFSET_MM)}" text-anchor="${anchor}" font-family="ui-monospace, Menlo, monospace" font-size="${fmtMm(SCALE_BAR_TICK_FONT_MM)}" fill="#11161D">${escapeXml(labelText)}</text>`,
    );
  }

  const metadataText = `Theia Checkerboard · ${v.cols}×${v.rows} inner corners (${fit.squaresX}×${fit.squaresY} squares) · ${fit.squareSizeMm.toFixed(1)} mm square`;
  const scaleCheckText = `${barLenMm} mm (${(barLenMm / MM_PER_INCH).toFixed(2)} in) SCALE CHECK`;
  const printNoteText = `Print at 100% / Actual Size (disable Fit to Page). Measure the ${barLenMm} mm bar with a ruler & mount flat on rigid backing.`;

  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${fmtMm(svgWidthMm)}mm" height="${fmtMm(svgHeightMm)}mm" viewBox="0 0 ${fmtMm(svgWidthMm)} ${fmtMm(svgHeightMm)}">`,
    `<title>${escapeXml(metadataText)}</title>`,
    `<rect x="0" y="0" width="${fmtMm(svgWidthMm)}" height="${fmtMm(svgHeightMm)}" fill="#FFFFFF"/>`,
    `<g data-checkerboard-squares="${fit.squaresX}x${fit.squaresY}" data-inner-corners="${v.cols}x${v.rows}" data-square-mm="${fmtMm(fit.squareSizeMm)}">`,
    squareRects.join('\n'),
    `</g>`,
    `<!-- Verification scale bar (${barLenMm} mm) and 1:1 print instructions -->`,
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
export function buildCheckerboardPrintHtml(spec: CheckerboardSvgSpec): string {
  const v = validateCheckerboardSpec(spec);
  const fit = checkCheckerboardPaperFit(spec, v.paper);
  const {svgWidthMm, svgHeightMm} = computeSvgCanvasDimensions(fit);
  const svg = generateCheckerboardSvg(spec);
  const pageSizeRule = fit.fitsSelectedPaper
    ? `${fit.paper} ${fit.orientation}`
    : `${fmtMm(svgWidthMm)}mm ${fmtMm(svgHeightMm)}mm`;
  const title = `Print Checkerboard ${v.cols}×${v.rows} (${fit.squareSizeMm.toFixed(1)} mm)`;
  const singlePageLockCss = fit.fitsSelectedPaper
    ? `width:${fmtMm(svgWidthMm)}mm;height:${fmtMm(svgHeightMm)}mm;overflow:hidden;`
    : '';

  return (
    `<!doctype html><html lang="en"><head><meta charset="utf-8"/>` +
    `<title>${escapeXml(title)}</title>` +
    `<style>` +
    `@page{size:${pageSizeRule};margin:0;}` +
    `html,body{margin:0;padding:0;background:#ffffff;${singlePageLockCss}}` +
    `svg{display:block;margin:0;page-break-inside:avoid;break-inside:avoid;}` +
    `</style>` +
    `</head><body>${svg}` +
    `<script>window.onload=function(){window.focus();window.print();};</script>` +
    `</body></html>`
  );
}

export function downloadCheckerboardSvg(spec: CheckerboardSvgSpec): void {
  const v = validateCheckerboardSpec(spec);
  const svg = generateCheckerboardSvg(spec);
  const blob = new Blob([svg], {type: 'image/svg+xml;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const mmLabel = Number(v.squareSizeMm.toFixed(1)).toString();
  a.href = url;
  a.download = `theia-checkerboard-${v.cols}x${v.rows}-${mmLabel}mm-${v.paper}.svg`;
  a.click();
  URL.revokeObjectURL(url);
}

export function printCheckerboardSvg(spec: CheckerboardSvgSpec): boolean {
  const html = buildCheckerboardPrintHtml(spec);
  const win = window.open('', '_blank');
  if (!win) {
    downloadCheckerboardSvg(spec);
    return false;
  }
  // Clear opener for reverse-tabnabbing safety after obtaining the window handle;
  // passing 'noopener'/'noreferrer' to window.open() forces browsers to return null.
  win.opener = null;
  win.document.open();
  win.document.write(html);
  win.document.close();
  return true;
}
