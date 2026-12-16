import {TransportError} from '../protocol/visionClient';
import {
  CALIBRATION_CELL_REQUIRED_SAMPLES,
  CALIBRATION_GRID_CELLS,
  CALIBRATION_GRID_DIM,
  CALIBRATION_MIN_CELLS_COVERED,
  CALIBRATION_MIN_SCALE_BUCKETS,
  type CalibrationBoardSpec,
  type CalibrationBoardType,
  type CalibrationSessionState,
  type CameraDisplayRotation,
} from '../types';

const HTTP_STATUS_FORBIDDEN = 403;
const HTTP_STATUS_SERVER_ERROR_MIN = 500;

export interface GridCellCoord {
  row: number;
  col: number;
}

export interface CalibrationTargetCell {
  sensorRow: number;
  sensorCol: number;
  displayRow: number;
  displayCol: number;
  /** Natural directional phrase in display orientation, e.g. "the top-left corner". */
  displayPhrase: string;
  /** Compact cell label in display orientation, e.g. "Top-L". */
  displayShortLabel: string;
}

export type CalibrationRejectionKind =
  | 'duplicate_pose'
  | 'duplicate_frame'
  | 'board_missing'
  | 'board_too_small'
  | 'board_out_of_bounds'
  | 'board_degenerate'
  | 'rejected';

export interface ClassifiedCalibrationCaptureError {
  blocking: boolean;
  kind: CalibrationRejectionKind | null;
  message: string;
}

export interface CalibrationInstructionResult {
  text: string;
  targetCell: CalibrationTargetCell | null;
  tone: 'neutral' | 'ready' | 'warn';
}

// Display-oriented 3x3 zone names (row-major: top/mid/bottom x left/center/right).
export const DISPLAY_CELL_SHORT_LABELS: readonly string[] = [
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

const DISPLAY_CELL_PHRASES: readonly string[] = [
  'the top-left corner',
  'the top-center edge',
  'the top-right corner',
  'the middle-left edge',
  'the center',
  'the middle-right edge',
  'the bottom-left corner',
  'the bottom-center edge',
  'the bottom-right corner',
];

// Matches kCorners in core/calibration_session.cc GuidanceLocked().
const SENSOR_CORNER_PRIORITY: readonly GridCellCoord[] = [
  {row: 0, col: 0},
  {row: 0, col: 2},
  {row: 2, col: 0},
  {row: 2, col: 2},
];

export function flattenCoverageGrid(grid: number[] | number[][] | undefined): number[] {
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

export function countCoveredCells(grid: readonly number[]): number {
  let covered = 0;
  for (let i = 0; i < CALIBRATION_GRID_CELLS; i++) {
    if ((grid[i] ?? 0) >= CALIBRATION_CELL_REQUIRED_SAMPLES) {
      covered += 1;
    }
  }
  return covered;
}

/** Maps a sensor-space 3x3 cell (row, col) into display-space cell coordinates for `rotDeg`. */
export function sensorToDisplayCell(
  sensorRow: number,
  sensorCol: number,
  rotDeg: CameraDisplayRotation,
): GridCellCoord {
  const maxIdx = CALIBRATION_GRID_DIM - 1;
  if (rotDeg === 90) {
    return {row: sensorCol, col: maxIdx - sensorRow};
  }
  if (rotDeg === 180) {
    return {row: maxIdx - sensorRow, col: maxIdx - sensorCol};
  }
  if (rotDeg === 270) {
    return {row: maxIdx - sensorCol, col: sensorRow};
  }
  return {row: sensorRow, col: sensorCol};
}

/** Maps a display-space 3x3 cell (row, col) back into sensor-space cell coordinates for `rotDeg`. */
export function displayToSensorCell(
  displayRow: number,
  displayCol: number,
  rotDeg: CameraDisplayRotation,
): GridCellCoord {
  const maxIdx = CALIBRATION_GRID_DIM - 1;
  if (rotDeg === 90) {
    return {row: maxIdx - displayCol, col: displayRow};
  }
  if (rotDeg === 180) {
    return {row: maxIdx - displayRow, col: maxIdx - displayCol};
  }
  if (rotDeg === 270) {
    return {row: displayCol, col: maxIdx - displayRow};
  }
  return {row: displayRow, col: displayCol};
}

function makeTargetCell(
  sensorRow: number,
  sensorCol: number,
  rotDeg: CameraDisplayRotation,
): CalibrationTargetCell {
  const display = sensorToDisplayCell(sensorRow, sensorCol, rotDeg);
  const displayIdx = display.row * CALIBRATION_GRID_DIM + display.col;
  return {
    sensorRow,
    sensorCol,
    displayRow: display.row,
    displayCol: display.col,
    displayPhrase: DISPLAY_CELL_PHRASES[displayIdx] ?? 'an uncovered zone',
    displayShortLabel: DISPLAY_CELL_SHORT_LABELS[displayIdx] ?? 'Zone',
  };
}

/**
 * Selects the next 3x3 zone to capture in exact backend priority order (center first
 * when empty, then the four corners, then any remaining uncovered cell) and returns
 * both sensor and display coordinates so canvas highlights, drawer grid, and text
 * instructions always agree at 0°, 90°, 180°, and 270°.
 */
export function findNextTargetCell(
  rawGrid: number[] | number[][] | undefined,
  rotDeg: CameraDisplayRotation,
  samplesCaptured: number,
): CalibrationTargetCell | null {
  const grid = flattenCoverageGrid(rawGrid);
  if (samplesCaptured <= 0) {
    return makeTargetCell(1, 1, rotDeg);
  }
  for (const corner of SENSOR_CORNER_PRIORITY) {
    const count = grid[corner.row * CALIBRATION_GRID_DIM + corner.col] ?? 0;
    if (count < CALIBRATION_CELL_REQUIRED_SAMPLES) {
      return makeTargetCell(corner.row, corner.col, rotDeg);
    }
  }
  for (let r = 0; r < CALIBRATION_GRID_DIM; r++) {
    for (let c = 0; c < CALIBRATION_GRID_DIM; c++) {
      const count = grid[r * CALIBRATION_GRID_DIM + c] ?? 0;
      if (count < CALIBRATION_CELL_REQUIRED_SAMPLES) {
        return makeTargetCell(r, c, rotDeg);
      }
    }
  }
  return null;
}

/**
 * Returns the single spatial zone that matches the active instruction, or null when
 * the current highest-priority step is distance, tilt, or ready-to-solve.
 * Canvas highlights, drawer 3x3 grid, and text instructions all consume this priority order.
 */
export function findHighlightedTargetCell(
  session: CalibrationSessionState,
  rotDeg: CameraDisplayRotation,
): CalibrationTargetCell | null {
  if (!session.active || session.ready_to_solve) return null;
  const grid = flattenCoverageGrid(session.coverage_grid);
  if (session.samples_captured <= 0) {
    return makeTargetCell(1, 1, rotDeg);
  }
  for (const corner of SENSOR_CORNER_PRIORITY) {
    if ((grid[corner.row * CALIBRATION_GRID_DIM + corner.col] ?? 0) < CALIBRATION_CELL_REQUIRED_SAMPLES) {
      return makeTargetCell(corner.row, corner.col, rotDeg);
    }
  }
  const scaleBucketsHit =
    (session.scale_buckets.near > 0 ? 1 : 0) +
    (session.scale_buckets.mid > 0 ? 1 : 0) +
    (session.scale_buckets.far > 0 ? 1 : 0);
  if (scaleBucketsHit < CALIBRATION_MIN_SCALE_BUCKETS || !session.skew_diversity_ok) {
    return null;
  }
  const covered = session.cells_covered ?? countCoveredCells(grid);
  if (covered < CALIBRATION_MIN_CELLS_COVERED) {
    return findNextTargetCell(grid, rotDeg, session.samples_captured);
  }
  return null;
}

export function boardDisplayNoun(boardType: CalibrationBoardType): string {
  switch (boardType) {
    case 'checkerboard':
      return 'checkerboard';
    case 'charuco':
      return 'ChArUco board';
    case 'asymmetric_circles':
      return 'circles grid';
    case 'single_tag':
      return 'AprilTag';
    case 'aprilgrid':
    default:
      return 'AprilGrid board';
  }
}

export function formatActiveBoardSummary(
  spec: CalibrationBoardSpec | undefined,
  fallbackType: CalibrationBoardType,
): string {
  const bt = spec?.board_type ?? fallbackType;
  if (bt === 'checkerboard') {
    return spec ? `Checkerboard ${spec.cols}×${spec.rows}` : 'Checkerboard';
  }
  if (bt === 'charuco') {
    return spec ? `ChArUco ${spec.cols}×${spec.rows}` : 'ChArUco';
  }
  if (bt === 'asymmetric_circles') {
    return spec ? `Circles ${spec.cols}×${spec.rows}` : 'Circles Grid';
  }
  if (bt === 'single_tag') {
    return 'Single AprilTag';
  }
  return spec ? `AprilGrid ${spec.cols}×${spec.rows}` : 'AprilGrid';
}

export function formatLiveDetectionMetric(params: {
  detected: boolean;
  boardType: CalibrationBoardType;
  matchedTags: number;
  matchedCorners: number;
  expectedCorners?: number;
}): string {
  if (!params.detected) return '—';
  if (params.boardType === 'checkerboard') {
    return params.expectedCorners
      ? `${params.matchedCorners}/${params.expectedCorners} corners`
      : `${params.matchedCorners} corners`;
  }
  if (params.boardType === 'charuco') {
    return `${params.matchedTags} markers · ${params.matchedCorners} corners`;
  }
  if (params.boardType === 'asymmetric_circles') {
    return params.expectedCorners
      ? `${params.matchedCorners}/${params.expectedCorners} centers`
      : `${params.matchedCorners} centers`;
  }
  return `${params.matchedTags} ${params.matchedTags === 1 ? 'tag' : 'tags'} · ${params.matchedCorners} corners`;
}

/**
 * Classifies calibration capture errors into routine local rejections (duplicate pose,
 * board missing/small/collinear) vs blocking faults (Match Lock, disconnect, resolution
 * mismatch, server error) that must surface globally immediately.
 */
export function classifyCalibrationCaptureError(
  err: unknown,
): ClassifiedCalibrationCaptureError {
  if (err instanceof TransportError) {
    const raw = err.message.trim();
    const lower = raw.toLowerCase();
    if (
      err.locked ||
      err.status === HTTP_STATUS_FORBIDDEN ||
      err.status === 0 ||
      err.status >= HTTP_STATUS_SERVER_ERROR_MIN ||
      lower.includes('not active') ||
      lower.includes('resolution does not match') ||
      lower.includes('is stale') ||
      lower.includes('no camera frame') ||
      lower.includes('no camera image')
    ) {
      return {
        blocking: true,
        kind: null,
        message: raw || 'Calibration capture failed.',
      };
    }
    if (lower.includes('too similar') || lower.includes('duplicate')) {
      return {
        blocking: false,
        kind: 'duplicate_pose',
        message: 'Move or tilt the board to a new angle.',
      };
    }
    if (lower.includes('already captured') || lower.includes('wait for a new frame')) {
      return {
        blocking: false,
        kind: 'duplicate_frame',
        message: 'Waiting for a fresh camera frame.',
      };
    }
    if (lower.includes('too small')) {
      return {
        blocking: false,
        kind: 'board_too_small',
        message: 'Move the board closer so it fills more of the frame.',
      };
    }
    if (lower.includes('outside image')) {
      return {
        blocking: false,
        kind: 'board_out_of_bounds',
        message: 'Keep the board inside the camera frame.',
      };
    }
    if (lower.includes('degenerate') || lower.includes('collinear')) {
      return {
        blocking: false,
        kind: 'board_degenerate',
        message: 'Hold the board flat with all corners clearly visible.',
      };
    }
    if (
      lower.includes('not detected') ||
      lower.includes('no board') ||
      lower.includes('no calibration') ||
      lower.includes('not enough') ||
      lower.includes('failed to detect') ||
      lower.includes('no checkerboard') ||
      lower.includes('no charuco') ||
      lower.includes('no circles') ||
      lower.includes('no matching')
    ) {
      return {
        blocking: false,
        kind: 'board_missing',
        message: 'Board not in view — hold the target clearly inside the frame.',
      };
    }
    return {
      blocking: false,
      kind: 'rejected',
      message: raw || 'Sample rejected — move or tilt the board and try again.',
    };
  }
  const msg = err instanceof Error ? err.message : String(err);
  return {
    blocking: true,
    kind: null,
    message: msg || 'Calibration capture failed.',
  };
}

/**
 * Returns the concise remaining requirement explaining why Solve Calibration is unavailable.
 */
export function describeRemainingSolveRequirement(
  session: CalibrationSessionState,
  rotDeg: CameraDisplayRotation,
): string | null {
  if (!session.active || session.ready_to_solve) return null;
  const grid = flattenCoverageGrid(session.coverage_grid);
  const covered = session.cells_covered ?? countCoveredCells(grid);
  const scaleBucketsHit =
    (session.scale_buckets.near > 0 ? 1 : 0) +
    (session.scale_buckets.mid > 0 ? 1 : 0) +
    (session.scale_buckets.far > 0 ? 1 : 0);

  if (session.samples_captured <= 0) {
    return 'Capture your first centered sample.';
  }
  for (const corner of SENSOR_CORNER_PRIORITY) {
    if ((grid[corner.row * CALIBRATION_GRID_DIM + corner.col] ?? 0) < CALIBRATION_CELL_REQUIRED_SAMPLES) {
      const target = makeTargetCell(corner.row, corner.col, rotDeg);
      return `Capture a sample in ${target.displayPhrase}.`;
    }
  }
  if (scaleBucketsHit < CALIBRATION_MIN_SCALE_BUCKETS) {
    if (session.scale_buckets.near === 0) return 'Capture a closer (near) view.';
    if (session.scale_buckets.far === 0) return 'Capture a farther (far) view.';
    return 'Capture a mid-range view.';
  }
  if (!session.skew_diversity_ok) {
    return 'Tilt the board 25–35° for perspective skew.';
  }
  if (covered < CALIBRATION_MIN_CELLS_COVERED) {
    const target = findNextTargetCell(grid, rotDeg, session.samples_captured);
    if (target) {
      return `Cover ${CALIBRATION_MIN_CELLS_COVERED - covered} more zone${CALIBRATION_MIN_CELLS_COVERED - covered === 1 ? '' : 's'} — move to ${target.displayPhrase}.`;
    }
    return `Cover at least ${CALIBRATION_MIN_CELLS_COVERED} of ${CALIBRATION_GRID_CELLS} grid zones.`;
  }
  if (session.samples_captured < session.min_samples) {
    const rem = session.min_samples - session.samples_captured;
    return `Capture ${rem} more varied ${rem === 1 ? 'sample' : 'samples'}.`;
  }
  if (session.scale_buckets.far === 0) return 'Capture a far view.';
  if (session.scale_buckets.near === 0) return 'Capture a near view.';
  return session.guidance || 'Capture additional varied views to unlock Solve.';
}

/**
 * Produces one single, consistent, rotation-aware instruction for the active calibration
 * session — never telling the operator to hold still and move the board at the same time,
 * and adapting cleanly to manual capture, Auto-Capture, and solve readiness.
 */
export function resolveCalibrationInstruction(params: {
  session: CalibrationSessionState;
  boardType: CalibrationBoardType;
  rotDeg: CameraDisplayRotation;
  displayedDetected: boolean;
  autoCapture: boolean;
  rejectionKind: CalibrationRejectionKind | null;
}): CalibrationInstructionResult {
  const {session, boardType, rotDeg, displayedDetected, autoCapture, rejectionKind} = params;
  const noun = boardDisplayNoun(boardType);

  if (session.ready_to_solve) {
    return {
      text: 'Coverage complete. Click Solve Calibration (or capture extra samples).',
      targetCell: null,
      tone: 'ready',
    };
  }

  const grid = flattenCoverageGrid(session.coverage_grid);
  const covered = session.cells_covered ?? countCoveredCells(grid);
  const targetCell = findHighlightedTargetCell(session, rotDeg);

  // If the operator just hit a duplicate-pose rejection, direct them to move/tilt
  // instead of telling them to hold steady.
  if (rejectionKind === 'duplicate_pose') {
    if (targetCell && session.samples_captured > 0) {
      return {
        text: `Move the ${noun} to ${targetCell.displayPhrase} or tilt to a new angle.`,
        targetCell,
        tone: 'warn',
      };
    }
    if (!session.skew_diversity_ok) {
      return {
        text: `Tilt the ${noun} 25–35° left/right or up/down to capture a distinct pose.`,
        targetCell: null,
        tone: 'warn',
      };
    }
    return {
      text: `Move or tilt the ${noun} to a different position or angle.`,
      targetCell,
      tone: 'warn',
    };
  }
  if (rejectionKind === 'board_too_small') {
    return {
      text: `Move the ${noun} closer so it fills more of the frame.`,
      targetCell,
      tone: 'warn',
    };
  }
  if (rejectionKind === 'board_out_of_bounds') {
    return {
      text: `Bring the ${noun} inside the camera frame.`,
      targetCell,
      tone: 'warn',
    };
  }
  if (rejectionKind === 'board_degenerate') {
    return {
      text: `Hold the ${noun} flatter with all corners clearly visible.`,
      targetCell,
      tone: 'warn',
    };
  }

  // Calm searching guidance (never an amber alarm — searching is normal while repositioning).
  if (!displayedDetected) {
    if (targetCell && session.samples_captured > 0) {
      return {
        text: `Hold the ${noun} in ${targetCell.displayPhrase} so the target is visible.`,
        targetCell,
        tone: 'neutral',
      };
    }
    if (boardType === 'charuco') {
      return {
        text: 'Show the ChArUco board in view (partial edges are supported).',
        targetCell,
        tone: 'neutral',
      };
    }
    if (boardType === 'asymmetric_circles') {
      return {
        text: 'Hold the circles grid flat in view with all dots visible.',
        targetCell,
        tone: 'neutral',
      };
    }
    return {
      text: `Hold the ${noun} flat and clearly visible inside the frame.`,
      targetCell,
      tone: 'neutral',
    };
  }

  // Board detected: guide the operator through the single highest-priority next requirement.
  if (session.samples_captured <= 0) {
    return {
      text: autoCapture
        ? `Hold the ${noun} steady in the center — auto-capturing.`
        : `Hold the ${noun} steady in the center and click Capture Sample.`,
      targetCell: makeTargetCell(1, 1, rotDeg),
      tone: 'neutral',
    };
  }

  for (const corner of SENSOR_CORNER_PRIORITY) {
    if ((grid[corner.row * CALIBRATION_GRID_DIM + corner.col] ?? 0) < CALIBRATION_CELL_REQUIRED_SAMPLES) {
      const target = makeTargetCell(corner.row, corner.col, rotDeg);
      return {
        text: `Move the ${noun} to ${target.displayPhrase}.`,
        targetCell: target,
        tone: 'neutral',
      };
    }
  }

  const scaleBucketsHit =
    (session.scale_buckets.near > 0 ? 1 : 0) +
    (session.scale_buckets.mid > 0 ? 1 : 0) +
    (session.scale_buckets.far > 0 ? 1 : 0);

  if (scaleBucketsHit < CALIBRATION_MIN_SCALE_BUCKETS) {
    if (session.scale_buckets.near === 0) {
      return {
        text: `Move the ${noun} closer for a near view.`,
        targetCell: null,
        tone: 'neutral',
      };
    }
    if (session.scale_buckets.far === 0) {
      return {
        text: `Move the ${noun} farther away for a far view.`,
        targetCell: null,
        tone: 'neutral',
      };
    }
    return {
      text: `Hold the ${noun} at a mid-range distance.`,
      targetCell: null,
      tone: 'neutral',
    };
  }
  if (!session.skew_diversity_ok) {
    return {
      text: `Tilt the ${noun} 25–35° left/right or up/down.`,
      targetCell: null,
      tone: 'neutral',
    };
  }
  if (covered < CALIBRATION_MIN_CELLS_COVERED) {
    const nextCell = findNextTargetCell(grid, rotDeg, session.samples_captured);
    if (nextCell) {
      return {
        text: `Move the ${noun} to ${nextCell.displayPhrase}.`,
        targetCell: nextCell,
        tone: 'neutral',
      };
    }
  }
  if (session.samples_captured < session.min_samples) {
    const rem = session.min_samples - session.samples_captured;
    return {
      text: autoCapture
        ? `Sweep ${rem} more varied ${rem === 1 ? 'view' : 'views'} — auto-capturing.`
        : `Capture ${rem} more varied ${rem === 1 ? 'view' : 'views'} across angles and distances.`,
      targetCell: null,
      tone: 'neutral',
    };
  }

  const remaining = describeRemainingSolveRequirement(session, rotDeg);
  return {
    text: remaining || `Move the ${noun} to a new angle or distance.`,
    targetCell,
    tone: 'neutral',
  };
}
