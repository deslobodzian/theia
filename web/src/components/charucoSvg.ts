// Pure client-side, zero-CDN printable ChArUco calibration target generator
// sized for 1:1 physical-millimeter printing on standard US Letter & A4 paper.
// Layout, square parity, and ArUco bit ordering match OpenCV 4.11 cv2.aruco.CharucoBoard
// (both OpenCV 4.7+ standard and OpenCV 3.x–4.6 / PhotonVision legacy_pattern layouts).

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
} from '../types';
import {
  ARUCO_MARKER_BORDER_BITS,
  type ArucoDictionaryId,
  getArucoDictionary,
  getArucoMarkerBitMatrix,
  isArucoDictionaryId,
} from './arucoDictionaries';

export type CharucoPaperSize = 'letter' | 'a4';
export type CharucoOrientation = 'landscape' | 'portrait';

export interface CharucoSvgSpec {
  /** Number of chessboard squares along the horizontal axis (inner corners X = squares_x - 1). */
  squares_x: number;
  /** Number of chessboard squares along the vertical axis (inner corners Y = squares_y - 1). */
  squares_y: number;
  /** Physical width/height of a single chessboard square in meters. */
  square_size_m: number;
  /** Physical width/height of each centered ArUco marker (including black outer border) in meters. */
  marker_size_m: number;
  /** Canonical OpenCV ArUco dictionary identifier. */
  dictionary: ArucoDictionaryId;
  /**
   * false (default): OpenCV 4.7+ standard layout — top-left square (0,0) is always black.
   * true: OpenCV 3.x–4.6 / PhotonVision legacy layout — bottom-left square is black,
   * so top-left square (0,0) is white with marker 0 whenever squares_y is even.
   */
  legacy_pattern?: boolean;
  /** Target home/office paper size for 1:1 printing (defaults to 'letter'). */
  paper_size?: CharucoPaperSize;
}

export interface CharucoPaperDescriptor {
  readonly id: CharucoPaperSize;
  readonly label: string;
  readonly shortMm: number;
  readonly longMm: number;
}

export interface CharucoPreset {
  readonly id: string;
  readonly label: string;
  readonly squares_x: number;
  readonly squares_y: number;
  readonly square_size_m: number;
  readonly marker_size_m: number;
  readonly dictionary: ArucoDictionaryId;
  readonly legacy_pattern: boolean;
}

export interface CharucoPaperFit {
  paperSize: CharucoPaperSize;
  orientation: CharucoOrientation;
  squaresX: number;
  squaresY: number;
  innerCols: number;
  innerRows: number;
  innerCorners: number;
  blackSquares: number;
  markerCount: number;
  dictionary: ArucoDictionaryId;
  legacyPattern: boolean;
  squareSizeMm: number;
  markerSizeMm: number;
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

// ChArUco validation bounds imported from web/src/types.ts (single source of truth
// matching core/charuco_detector.hpp & core/calibration_session.hpp).
export const MIN_CHARUCO_SQUARES = MIN_CHARUCO_DIM;
export const MAX_CHARUCO_SQUARES = MAX_CHARUCO_DIM;
export {
  DEFAULT_CHARUCO_MARKER_SIZE_M,
  DEFAULT_CHARUCO_SQUARE_SIZE_M,
  MAX_CHARUCO_MARKER_RATIO,
  MAX_CHARUCO_SQUARE_SIZE_M,
  MIN_CHARUCO_SQUARE_SIZE_M,
};
export const MIN_CHARUCO_MARKER_RATIO = 0.2; // Minimum marker/square ratio for legible printed bits

// Normal-paper default: 9x6 squares (8x5 = 40 inner corners, 27 markers), 25 mm square,
// 18.75 mm (0.75x) marker, 5x5_100 -> 225x150 mm; fits BOTH US Letter and A4 landscape.
export const DEFAULT_CHARUCO_SQUARES_X = DEFAULT_CHARUCO_COLS;
export const DEFAULT_CHARUCO_SQUARES_Y = DEFAULT_CHARUCO_ROWS;
export const DEFAULT_CHARUCO_MARKER_RATIO = 0.75;
export const DEFAULT_CHARUCO_DICTIONARY: ArucoDictionaryId = '5x5_100';
export const DEFAULT_CHARUCO_LEGACY_PATTERN = false;
export const DEFAULT_CHARUCO_PAPER_SIZE: CharucoPaperSize = 'letter';

export const DEFAULT_CHARUCO_SPEC: Readonly<Required<CharucoSvgSpec>> = {
  squares_x: DEFAULT_CHARUCO_SQUARES_X,
  squares_y: DEFAULT_CHARUCO_SQUARES_Y,
  square_size_m: DEFAULT_CHARUCO_SQUARE_SIZE_M,
  marker_size_m: DEFAULT_CHARUCO_MARKER_SIZE_M,
  dictionary: DEFAULT_CHARUCO_DICTIONARY,
  legacy_pattern: DEFAULT_CHARUCO_LEGACY_PATTERN,
  paper_size: DEFAULT_CHARUCO_PAPER_SIZE,
};

// Standard home/office paper dimensions in physical millimeters (ANSI Letter 8.5x11", ISO 216 A4).
export const CHARUCO_PAPERS: Readonly<Record<CharucoPaperSize, CharucoPaperDescriptor>> = {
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

// Wide-FOV normal-paper preset (7x5 squares @ 32 mm = 224x160 mm; fits both US Letter & A4 landscape).
const WIDE_FOV_PRESET_SQUARES_X = 7;
const WIDE_FOV_PRESET_SQUARES_Y = 5;
const WIDE_FOV_PRESET_SQUARE_SIZE_M = 0.032;
const WIDE_FOV_PRESET_MARKER_SIZE_M = 0.024;

export const CHARUCO_PAPER_PRESETS: readonly CharucoPreset[] = [
  {
    id: 'letter-a4-9x6-5x5',
    label: '9×6 · 25 mm · 5×5 (100) — Letter/A4',
    squares_x: DEFAULT_CHARUCO_SQUARES_X,
    squares_y: DEFAULT_CHARUCO_SQUARES_Y,
    square_size_m: DEFAULT_CHARUCO_SQUARE_SIZE_M,
    marker_size_m: DEFAULT_CHARUCO_MARKER_SIZE_M,
    dictionary: DEFAULT_CHARUCO_DICTIONARY,
    legacy_pattern: false,
  },
  {
    id: 'wide-fov-7x5-5x5',
    label: '7×5 · 32 mm · 5×5 (100) — Wide FOV',
    squares_x: WIDE_FOV_PRESET_SQUARES_X,
    squares_y: WIDE_FOV_PRESET_SQUARES_Y,
    square_size_m: WIDE_FOV_PRESET_SQUARE_SIZE_M,
    marker_size_m: WIDE_FOV_PRESET_MARKER_SIZE_M,
    dictionary: DEFAULT_CHARUCO_DICTIONARY,
    legacy_pattern: false,
  },
  {
    id: 'photonvision-legacy-9x6-5x5',
    label: '9×6 · 25 mm · 5×5 Legacy (OpenCV <4.7)',
    squares_x: DEFAULT_CHARUCO_SQUARES_X,
    squares_y: DEFAULT_CHARUCO_SQUARES_Y,
    square_size_m: DEFAULT_CHARUCO_SQUARE_SIZE_M,
    marker_size_m: DEFAULT_CHARUCO_MARKER_SIZE_M,
    dictionary: DEFAULT_CHARUCO_DICTIONARY,
    legacy_pattern: true,
  },
];

// Physical layout constants in millimeters for 1:1 home/office printing.
// Typical laser/inkjet unprintable edge margins are 4.2-6.4 mm; 8 mm provides safe clearance
// and guarantees a crisp pure-white quiet border around every outer chessboard square.
export const CHARUCO_PAPER_PRINTER_MARGIN_MM = 8.0;
export const CHARUCO_QUIET_GAP_MM = 6.0; // White quiet band between board bottom and verification ruler
export const CHARUCO_FOOTER_HEIGHT_MM = 16.0; // Verification ruler bar + metadata + 1:1 print note
const FOOTER_INSET_EXTRA_MM = 2.0; // Additional horizontal inset inside printer margin for footer text
const CELL_SEAM_OVERLAP_MM = 0.04; // Prevents anti-aliased hairline seams between adjacent white marker cells
const MAX_SEAM_OVERLAP_CELL_RATIO = 0.04; // Cap seam overlap relative to cell size for small markers
const FIT_TOLERANCE_MM = 1e-6; // IEEE-754 rounding guard when comparing exact millimeter dimensions
const RATIO_TOLERANCE = 1e-9; // IEEE-754 guard on ratio boundary comparisons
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
const FOOTER_META_FONT_MM = 2.7;
const FOOTER_NOTE_Y_OFFSET_MM = 15.0;
const FOOTER_NOTE_FONT_MM = 2.4;
const COORD_PRECISION_DIGITS = 3;

interface ValidatedCharucoSpec {
  squaresX: number;
  squaresY: number;
  squareSizeM: number;
  squareSizeMm: number;
  markerSizeM: number;
  markerSizeMm: number;
  dictionary: ArucoDictionaryId;
  legacyPattern: boolean;
  paperSize: CharucoPaperSize;
  markerCount: number;
  blackSquares: number;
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

/**
 * Returns true if chessboard square (col, row) holds a white background + ArUco marker,
 * or false if it is a solid black square. Row 0 is the top row, col 0 is the left column.
 *
 * Matches OpenCV 4.11 cv2.aruco.CharucoBoard:
 * - legacyPattern = false (OpenCV 4.7+): top-left (0, 0) is always black -> markers on (col + row) % 2 === 1.
 * - legacyPattern = true (OpenCV 3.x-4.6 / PhotonVision): bottom-left (0, squaresY - 1) is black ->
 *   markers on (col + row + squaresY) % 2 === 0 (so (0, 0) is white + marker 0 when squaresY is even).
 */
export function isCharucoMarkerSquare(
  col: number,
  row: number,
  squaresY: number,
  legacyPattern: boolean,
): boolean {
  if (legacyPattern) {
    return (col + row + squaresY) % 2 === 0;
  }
  return (col + row) % 2 === 1;
}

function validateCharucoSpec(
  spec: CharucoSvgSpec,
  paperOverride?: CharucoPaperSize,
): ValidatedCharucoSpec {
  if (
    !Number.isInteger(spec.squares_x) ||
    spec.squares_x < MIN_CHARUCO_SQUARES ||
    spec.squares_x > MAX_CHARUCO_SQUARES
  ) {
    throw new Error(
      `ChArUco squares_x must be an integer in [${MIN_CHARUCO_SQUARES}, ${MAX_CHARUCO_SQUARES}]; got ${String(spec.squares_x)}.`,
    );
  }
  if (
    !Number.isInteger(spec.squares_y) ||
    spec.squares_y < MIN_CHARUCO_SQUARES ||
    spec.squares_y > MAX_CHARUCO_SQUARES
  ) {
    throw new Error(
      `ChArUco squares_y must be an integer in [${MIN_CHARUCO_SQUARES}, ${MAX_CHARUCO_SQUARES}]; got ${String(spec.squares_y)}.`,
    );
  }
  if (
    typeof spec.square_size_m !== 'number' ||
    !Number.isFinite(spec.square_size_m) ||
    spec.square_size_m < MIN_CHARUCO_SQUARE_SIZE_M ||
    spec.square_size_m > MAX_CHARUCO_SQUARE_SIZE_M
  ) {
    throw new Error(
      `ChArUco square_size_m must be finite and in [${MIN_CHARUCO_SQUARE_SIZE_M}, ${MAX_CHARUCO_SQUARE_SIZE_M}] m; got ${String(spec.square_size_m)}.`,
    );
  }
  if (typeof spec.marker_size_m !== 'number' || !Number.isFinite(spec.marker_size_m)) {
    throw new Error(`ChArUco marker_size_m must be finite; got ${String(spec.marker_size_m)}.`);
  }
  const minMarkerSizeM = spec.square_size_m * MIN_CHARUCO_MARKER_RATIO;
  const maxMarkerSizeM = spec.square_size_m * MAX_CHARUCO_MARKER_RATIO;
  if (
    spec.marker_size_m < minMarkerSizeM - RATIO_TOLERANCE ||
    spec.marker_size_m > maxMarkerSizeM + RATIO_TOLERANCE
  ) {
    throw new Error(
      `ChArUco marker_size_m must be within [${MIN_CHARUCO_MARKER_RATIO}, ${MAX_CHARUCO_MARKER_RATIO}] × square_size_m (${(minMarkerSizeM * MM_PER_M).toFixed(2)}–${(maxMarkerSizeM * MM_PER_M).toFixed(2)} mm); got ${(spec.marker_size_m * MM_PER_M).toFixed(2)} mm.`,
    );
  }
  if (typeof spec.dictionary !== 'string' || !isArucoDictionaryId(spec.dictionary)) {
    throw new Error(`Unsupported ChArUco ArUco dictionary "${String(spec.dictionary)}".`);
  }
  const dict = getArucoDictionary(spec.dictionary);
  const legacyPattern = spec.legacy_pattern ?? DEFAULT_CHARUCO_LEGACY_PATTERN;
  if (typeof legacyPattern !== 'boolean') {
    throw new Error(`ChArUco legacy_pattern must be a boolean; got ${String(legacyPattern)}.`);
  }

  const totalSquares = spec.squares_x * spec.squares_y;
  const markerCount = Math.floor(totalSquares / 2);
  if (markerCount > dict.markerCount) {
    throw new Error(
      `ChArUco ${spec.squares_x}×${spec.squares_y} requires ${markerCount} markers, exceeding ${dict.opencvName} capacity (${dict.markerCount}).`,
    );
  }

  const paperSize = paperOverride ?? spec.paper_size ?? DEFAULT_CHARUCO_PAPER_SIZE;
  if (paperSize !== 'letter' && paperSize !== 'a4') {
    throw new Error(
      `Unsupported paper_size "${String(paperSize)}"; expected 'letter' or 'a4'.`,
    );
  }

  return {
    squaresX: spec.squares_x,
    squaresY: spec.squares_y,
    squareSizeM: spec.square_size_m,
    squareSizeMm: spec.square_size_m * MM_PER_M,
    markerSizeM: spec.marker_size_m,
    markerSizeMm: spec.marker_size_m * MM_PER_M,
    dictionary: spec.dictionary,
    legacyPattern,
    paperSize,
    markerCount,
    blackSquares: totalSquares - markerCount,
  };
}

function selectOrientation(squaresX: number, squaresY: number): CharucoOrientation {
  // Landscape when wider than tall; portrait when taller than wide or square
  // (footer consumes vertical height, so portrait maximizes square size for square boards).
  return squaresX > squaresY ? 'landscape' : 'portrait';
}

function paperBoxFor(
  paperSize: CharucoPaperSize,
  orientation: CharucoOrientation,
): {
  pageWidthMm: number;
  pageHeightMm: number;
  printableWidthMm: number;
  printableHeightMm: number;
  maxBoardWidthMm: number;
  maxBoardHeightMm: number;
} {
  const dims = CHARUCO_PAPERS[paperSize];
  const pageWidthMm = orientation === 'landscape' ? dims.longMm : dims.shortMm;
  const pageHeightMm = orientation === 'landscape' ? dims.shortMm : dims.longMm;
  const printableWidthMm = pageWidthMm - CHARUCO_PAPER_PRINTER_MARGIN_MM * 2;
  const printableHeightMm = pageHeightMm - CHARUCO_PAPER_PRINTER_MARGIN_MM * 2;
  const maxBoardWidthMm = printableWidthMm;
  const maxBoardHeightMm =
    printableHeightMm - CHARUCO_QUIET_GAP_MM - CHARUCO_FOOTER_HEIGHT_MM;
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
  const minMm = MIN_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
  const maxMm = MAX_CHARUCO_SQUARE_SIZE_M * MM_PER_M;
  const floored =
    Math.floor((rawMm + FIT_TOLERANCE_MM) / RECOMMENDED_SQUARE_QUANTUM_MM) *
    RECOMMENDED_SQUARE_QUANTUM_MM;
  return Number(Math.max(minMm, Math.min(maxMm, floored)).toFixed(1));
}

/**
 * Evaluates physical ChArUco board dimensions against standard US Letter and A4 printable
 * bounds, automatically choosing landscape or portrait orientation to match board aspect ratio.
 */
export function checkCharucoPaperFit(
  spec: CharucoSvgSpec,
  paperSize?: CharucoPaperSize,
): CharucoPaperFit {
  const v = validateCharucoSpec(spec, paperSize);
  const orientation = selectOrientation(v.squaresX, v.squaresY);
  const boardWidthMm = v.squaresX * v.squareSizeMm;
  const boardHeightMm = v.squaresY * v.squareSizeMm;

  const selectedBox = paperBoxFor(v.paperSize, orientation);
  const letterBox = paperBoxFor('letter', orientation);
  const a4Box = paperBoxFor('a4', orientation);

  const fitsBox = (box: ReturnType<typeof paperBoxFor>): boolean =>
    boardWidthMm <= box.maxBoardWidthMm + FIT_TOLERANCE_MM &&
    boardHeightMm <= box.maxBoardHeightMm + FIT_TOLERANCE_MM;

  const fitsSelectedPaper = fitsBox(selectedBox);
  const fitsLetter = fitsBox(letterBox);
  const fitsA4 = fitsBox(a4Box);

  const maxSqSelectedRaw = Math.min(
    selectedBox.maxBoardWidthMm / v.squaresX,
    selectedBox.maxBoardHeightMm / v.squaresY,
  );
  const maxSqBothRaw = Math.min(
    letterBox.maxBoardWidthMm / v.squaresX,
    letterBox.maxBoardHeightMm / v.squaresY,
    a4Box.maxBoardWidthMm / v.squaresX,
    a4Box.maxBoardHeightMm / v.squaresY,
  );

  const innerCols = v.squaresX - 1;
  const innerRows = v.squaresY - 1;

  return {
    paperSize: v.paperSize,
    orientation,
    squaresX: v.squaresX,
    squaresY: v.squaresY,
    innerCols,
    innerRows,
    innerCorners: innerCols * innerRows,
    blackSquares: v.blackSquares,
    markerCount: v.markerCount,
    dictionary: v.dictionary,
    legacyPattern: v.legacyPattern,
    squareSizeMm: v.squareSizeMm,
    markerSizeMm: v.markerSizeMm,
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

function computeSvgCanvasDimensions(fit: CharucoPaperFit): {
  svgWidthMm: number;
  svgHeightMm: number;
} {
  const requiredWidthMm = fit.boardWidthMm + CHARUCO_PAPER_PRINTER_MARGIN_MM * 2;
  const requiredHeightMm =
    fit.boardHeightMm +
    CHARUCO_PAPER_PRINTER_MARGIN_MM * 2 +
    CHARUCO_QUIET_GAP_MM +
    CHARUCO_FOOTER_HEIGHT_MM;
  return {
    svgWidthMm: fit.fitsSelectedPaper
      ? fit.pageWidthMm
      : Math.max(fit.pageWidthMm, requiredWidthMm),
    svgHeightMm: fit.fitsSelectedPaper
      ? fit.pageHeightMm
      : Math.max(fit.pageHeightMm, requiredHeightMm),
  };
}

function renderArucoMarkerGroup(
  dictionary: ArucoDictionaryId,
  markerId: number,
  squareCol: number,
  squareRow: number,
  xMm: number,
  yMm: number,
  markerSizeMm: number,
): string {
  const dict = getArucoDictionary(dictionary);
  const gridCells = dict.markerBits + ARUCO_MARKER_BORDER_BITS * 2;
  const cellMm = markerSizeMm / gridCells;
  const seamOverlapMm = Math.min(CELL_SEAM_OVERLAP_MM, cellMm * MAX_SEAM_OVERLAP_CELL_RATIO);
  const halfOverlapMm = seamOverlapMm * 0.5;
  const whiteCellMm = cellMm + seamOverlapMm;
  const bitMatrix = getArucoMarkerBitMatrix(dictionary, markerId);

  const rects: string[] = [
    `<rect x="${fmtMm(xMm)}" y="${fmtMm(yMm)}" width="${fmtMm(markerSizeMm)}" height="${fmtMm(markerSizeMm)}" fill="#000000"/>`,
  ];

  for (let br = 0; br < dict.markerBits; br++) {
    for (let bc = 0; bc < dict.markerBits; bc++) {
      if (bitMatrix[br][bc]) {
        const rx = xMm + (bc + ARUCO_MARKER_BORDER_BITS) * cellMm - halfOverlapMm;
        const ry = yMm + (br + ARUCO_MARKER_BORDER_BITS) * cellMm - halfOverlapMm;
        rects.push(
          `<rect x="${fmtMm(rx)}" y="${fmtMm(ry)}" width="${fmtMm(whiteCellMm)}" height="${fmtMm(whiteCellMm)}" fill="#FFFFFF"/>`,
        );
      }
    }
  }

  return `<g data-marker-id="${markerId}" data-square-col="${squareCol}" data-square-row="${squareRow}">${rects.join('')}</g>`;
}

/**
 * Generates an exact 1:1 physical-millimeter printable SVG ChArUco board matching
 * OpenCV 4.11 cv2.aruco.CharucoBoard (standard or legacy_pattern layout).
 * Black chessboard squares are drawn with zero corner overlap so every inner saddle
 * corner is geometrically exact.
 */
export function generateCharucoSvg(spec: CharucoSvgSpec): string {
  const v = validateCharucoSpec(spec);
  const dict = getArucoDictionary(v.dictionary);
  const fit = checkCharucoPaperFit(spec, v.paperSize);
  const {svgWidthMm, svgHeightMm} = computeSvgCanvasDimensions(fit);

  const contentHeightMm =
    fit.boardHeightMm + CHARUCO_QUIET_GAP_MM + CHARUCO_FOOTER_HEIGHT_MM;
  const boardX = (svgWidthMm - fit.boardWidthMm) * 0.5;
  const boardY = (svgHeightMm - contentHeightMm) * 0.5;
  const markerOffsetMm = (v.squareSizeMm - v.markerSizeMm) * 0.5;

  const blackSquareRects: string[] = [];
  const markerGroups: string[] = [];
  let nextMarkerId = 0;

  for (let r = 0; r < v.squaresY; r++) {
    for (let c = 0; c < v.squaresX; c++) {
      const sx = boardX + c * v.squareSizeMm;
      const sy = boardY + r * v.squareSizeMm;
      if (isCharucoMarkerSquare(c, r, v.squaresY, v.legacyPattern)) {
        markerGroups.push(
          renderArucoMarkerGroup(
            v.dictionary,
            nextMarkerId,
            c,
            r,
            sx + markerOffsetMm,
            sy + markerOffsetMm,
            v.markerSizeMm,
          ),
        );
        nextMarkerId += 1;
      } else {
        blackSquareRects.push(
          `<rect x="${fmtMm(sx)}" y="${fmtMm(sy)}" width="${fmtMm(v.squareSizeMm)}" height="${fmtMm(v.squareSizeMm)}" fill="#000000"/>`,
        );
      }
    }
  }

  const footerTopY = boardY + fit.boardHeightMm + CHARUCO_QUIET_GAP_MM;
  const footerLeftX = CHARUCO_PAPER_PRINTER_MARGIN_MM + FOOTER_INSET_EXTRA_MM;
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

  const squareMmText = Number(v.squareSizeMm.toFixed(2)).toString();
  const markerMmText = Number(v.markerSizeMm.toFixed(2)).toString();
  const legacySuffix = v.legacyPattern ? ' · Legacy (<4.7)' : '';
  const metadataText = `Theia ChArUco · ${v.squaresX}×${v.squaresY} squares (${fit.innerCols}×${fit.innerRows} corners, ${fit.markerCount} markers) · ${squareMmText}/${markerMmText} mm · ${dict.opencvName}${legacySuffix}`;
  const scaleCheckText = `${barLenMm} mm (${(barLenMm / MM_PER_INCH).toFixed(2)} in) SCALE CHECK`;
  const printNoteText = `Print at 100% / Actual Size (disable Fit to Page). Measure the ${barLenMm} mm bar with a ruler & mount flat on rigid backing.`;

  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${fmtMm(svgWidthMm)}mm" height="${fmtMm(svgHeightMm)}mm" viewBox="0 0 ${fmtMm(svgWidthMm)} ${fmtMm(svgHeightMm)}">`,
    `<title>${escapeXml(metadataText)}</title>`,
    `<rect x="0" y="0" width="${fmtMm(svgWidthMm)}" height="${fmtMm(svgHeightMm)}" fill="#FFFFFF"/>`,
    `<g data-charuco-board="${v.squaresX}x${v.squaresY}" data-inner-corners="${fit.innerCols}x${fit.innerRows}" data-square-mm="${fmtMm(v.squareSizeMm)}" data-marker-mm="${fmtMm(v.markerSizeMm)}" data-dictionary="${escapeXml(v.dictionary)}" data-legacy-pattern="${String(v.legacyPattern)}">`,
    `<g data-charuco-squares="${blackSquareRects.length}">`,
    blackSquareRects.join('\n'),
    `</g>`,
    `<g data-charuco-markers="${markerGroups.length}">`,
    markerGroups.join('\n'),
    `</g>`,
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
export function buildCharucoPrintHtml(spec: CharucoSvgSpec): string {
  const v = validateCharucoSpec(spec);
  const fit = checkCharucoPaperFit(spec, v.paperSize);
  const {svgWidthMm, svgHeightMm} = computeSvgCanvasDimensions(fit);
  const svg = generateCharucoSvg(spec);
  const pageSizeRule = fit.fitsSelectedPaper
    ? `${fit.paperSize} ${fit.orientation}`
    : `${fmtMm(svgWidthMm)}mm ${fmtMm(svgHeightMm)}mm`;
  const title = `Print ChArUco ${v.squaresX}×${v.squaresY} (${Number(v.squareSizeMm.toFixed(1))} mm, ${v.dictionary})`;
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

export function downloadCharucoSvg(spec: CharucoSvgSpec): void {
  const v = validateCharucoSpec(spec);
  const svg = generateCharucoSvg(spec);
  const blob = new Blob([svg], {type: 'image/svg+xml;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const sqMmLabel = Number(v.squareSizeMm.toFixed(1)).toString();
  const legacyTag = v.legacyPattern ? '-legacy' : '';
  a.href = url;
  a.download = `theia-charuco-${v.squaresX}x${v.squaresY}-${sqMmLabel}mm-${v.dictionary}${legacyTag}-${v.paperSize}.svg`;
  a.click();
  URL.revokeObjectURL(url);
}

export function printCharucoSvg(spec: CharucoSvgSpec): boolean {
  const html = buildCharucoPrintHtml(spec);
  // Omit 'noopener,noreferrer' in windowFeatures because HTML Living Standard forces
  // window.open(..., 'noopener') to return null; sever opener explicitly after writing HTML.
  const win = window.open('', '_blank');
  if (!win) {
    downloadCharucoSvg(spec);
    return false;
  }
  win.document.open();
  win.document.write(html);
  win.document.close();
  win.opener = null;
  return true;
}
