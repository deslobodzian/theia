import {describe, expect, it} from 'vitest';
import {TransportError} from '../protocol/visionClient';
import type {CalibrationSessionState, CameraDisplayRotation} from '../types';
import {
  classifyCalibrationCaptureError,
  countCoveredCells,
  describeRemainingSolveRequirement,
  displayToSensorCell,
  findHighlightedTargetCell,
  flattenCoverageGrid,
  formatActiveBoardSummary,
  formatLiveDetectionMetric,
  resolveCalibrationInstruction,
  sensorToDisplayCell,
} from './calibrationGuidance';

function makeSession(
  overrides: Partial<CalibrationSessionState> = {},
): CalibrationSessionState {
  return {
    active: true,
    resolution_key: '1280x720',
    samples_captured: 1,
    min_samples: 12,
    coverage_grid: [0, 0, 0, 0, 1, 0, 0, 0, 0],
    scale_buckets: {near: 0, mid: 1, far: 0},
    skew_diversity_ok: false,
    ready_to_solve: false,
    guidance: '',
    last_reproj_error_px: null,
    last_quality_label: null,
    error: null,
    ...overrides,
  };
}

describe('calibrationGuidance rotation agreement and single unified instruction', () => {
  it('roundtrips sensorToDisplayCell and displayToSensorCell identically across 0°, 90°, 180°, and 270°', () => {
    const rotations: CameraDisplayRotation[] = [0, 90, 180, 270];
    for (const rot of rotations) {
      for (let sr = 0; sr < 3; sr++) {
        for (let sc = 0; sc < 3; sc++) {
          const disp = sensorToDisplayCell(sr, sc, rot);
          const back = displayToSensorCell(disp.row, disp.col, rot);
          expect(back, `rot=${rot} (${sr},${sc})`).toEqual({row: sr, col: sc});
        }
      }
    }
  });

  it('aligns directional instructions, highlighted target cells, and display grid cells across all 4 rotations', () => {
    // Center covered; first uncovered sensor corner is (0, 0).
    const session = makeSession({
      samples_captured: 1,
      coverage_grid: [0, 0, 0, 0, 1, 0, 0, 0, 0],
    });

    const expected: Array<{
      rot: CameraDisplayRotation;
      displayRow: number;
      displayCol: number;
      phrase: string;
    }> = [
      {rot: 0, displayRow: 0, displayCol: 0, phrase: 'the top-left corner'},
      {rot: 90, displayRow: 0, displayCol: 2, phrase: 'the top-right corner'},
      {rot: 180, displayRow: 2, displayCol: 2, phrase: 'the bottom-right corner'},
      {rot: 270, displayRow: 2, displayCol: 0, phrase: 'the bottom-left corner'},
    ];

    for (const {rot, displayRow, displayCol, phrase} of expected) {
      const target = findHighlightedTargetCell(session, rot);
      expect(target).not.toBeNull();
      expect(target!.sensorRow).toBe(0);
      expect(target!.sensorCol).toBe(0);
      expect(target!.displayRow).toBe(displayRow);
      expect(target!.displayCol).toBe(displayCol);
      expect(target!.displayPhrase).toBe(phrase);

      const instruction = resolveCalibrationInstruction({
        session,
        boardType: 'checkerboard',
        rotDeg: rot,
        displayedDetected: true,
        autoCapture: false,
        rejectionKind: null,
      });
      expect(instruction.targetCell).toEqual(target);
      expect(instruction.text).toContain(phrase);
      expect(instruction.tone).toBe('neutral');
    }
  });

  it('adapts instructions cleanly to searching, manual capture, Auto-Capture, duplicate poses, and solve readiness without contradicting itself', () => {
    const emptySession = makeSession({
      samples_captured: 0,
      coverage_grid: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      scale_buckets: {near: 0, mid: 0, far: 0},
    });

    // Searching is normal -> calm neutral tone, never amber warning
    const searching = resolveCalibrationInstruction({
      session: emptySession,
      boardType: 'checkerboard',
      rotDeg: 0,
      displayedDetected: false,
      autoCapture: false,
      rejectionKind: null,
    });
    expect(searching.tone).toBe('neutral');
    expect(searching.text).not.toContain('Capture Sample');

    // Manual capture on first frame prompts clicking Capture Sample
    const manualFirst = resolveCalibrationInstruction({
      session: emptySession,
      boardType: 'checkerboard',
      rotDeg: 0,
      displayedDetected: true,
      autoCapture: false,
      rejectionKind: null,
    });
    expect(manualFirst.text).toContain('Capture Sample');

    // Auto-Capture MUST NOT prompt clicking Capture Sample
    const autoFirst = resolveCalibrationInstruction({
      session: emptySession,
      boardType: 'checkerboard',
      rotDeg: 0,
      displayedDetected: true,
      autoCapture: true,
      rejectionKind: null,
    });
    expect(autoFirst.text).not.toContain('Capture Sample');
    expect(autoFirst.text.toLowerCase()).toContain('auto-capturing');

    // Duplicate pose steers operator to move/tilt rather than telling them to hold steady
    const dupPose = resolveCalibrationInstruction({
      session: makeSession({
        samples_captured: 2,
        coverage_grid: [1, 0, 0, 0, 1, 0, 0, 0, 0],
      }),
      boardType: 'checkerboard',
      rotDeg: 0,
      displayedDetected: true,
      autoCapture: true,
      rejectionKind: 'duplicate_pose',
    });
    expect(dupPose.tone).toBe('warn');
    expect(dupPose.text.toLowerCase()).not.toContain('hold');
    expect(dupPose.text).toContain('the top-right corner');

    // Ready to solve -> green ready tone, no highlighted zone
    const ready = resolveCalibrationInstruction({
      session: makeSession({
        samples_captured: 12,
        coverage_grid: [1, 1, 1, 1, 2, 1, 1, 1, 1],
        scale_buckets: {near: 4, mid: 4, far: 4},
        skew_diversity_ok: true,
        ready_to_solve: true,
      }),
      boardType: 'checkerboard',
      rotDeg: 0,
      displayedDetected: true,
      autoCapture: false,
      rejectionKind: null,
    });
    expect(ready.tone).toBe('ready');
    expect(ready.targetCell).toBeNull();
    expect(ready.text).toContain('Solve Calibration');
  });

  it('explains remaining solve requirements when min_samples is met but ready_to_solve is false, aligning with backend 1-sample cell & 2-scale rules', () => {
    expect(countCoveredCells(flattenCoverageGrid([1, 1, 1, 0, 1, 0, 1, 1, 1]))).toBe(7);

    // 12 samples all in mid bucket -> missing second distance bucket (near or far)
    const needDistance = makeSession({
      samples_captured: 12,
      min_samples: 12,
      coverage_grid: [2, 1, 2, 1, 2, 1, 2, 0, 1],
      scale_buckets: {near: 0, mid: 12, far: 0},
      skew_diversity_ok: true,
      ready_to_solve: false,
    });
    expect(describeRemainingSolveRequirement(needDistance, 0)).toContain('near');
    expect(findHighlightedTargetCell(needDistance, 0)).toBeNull();

    // Near + mid satisfied (2 buckets hit), missing tilt
    const needTilt = makeSession({
      samples_captured: 12,
      min_samples: 12,
      coverage_grid: [2, 1, 2, 1, 2, 1, 2, 0, 1],
      scale_buckets: {near: 4, mid: 8, far: 0},
      skew_diversity_ok: false,
      ready_to_solve: false,
    });
    expect(describeRemainingSolveRequirement(needTilt, 0)).toContain('Tilt');
    expect(findHighlightedTargetCell(needTilt, 0)).toBeNull();

    // 2 distances + tilt satisfied, only 6 zones covered -> highlights missing 7th zone!
    const needZone = makeSession({
      samples_captured: 12,
      min_samples: 12,
      coverage_grid: [2, 0, 2, 0, 4, 0, 2, 1, 1],
      scale_buckets: {near: 4, mid: 8, far: 0},
      skew_diversity_ok: true,
      ready_to_solve: false,
    });
    const rem = describeRemainingSolveRequirement(needZone, 0);
    expect(rem).toContain('1 more zone');
    expect(rem).toContain('the top-center edge');
    const hl = findHighlightedTargetCell(needZone, 0);
    expect(hl?.displayRow).toBe(0);
    expect(hl?.displayCol).toBe(1);
  });

  it('classifies routine calibration capture rejections as local non-blocking and safety/transport errors as blocking', () => {
    const dup = classifyCalibrationCaptureError(
      new TransportError(
        400,
        'board pose is too similar to an existing sample; move or tilt the board before capturing',
      ),
    );
    expect(dup.blocking).toBe(false);
    expect(dup.kind).toBe('duplicate_pose');
    expect(dup.message).toContain('Move or tilt');

    const tooSmall = classifyCalibrationCaptureError(
      new TransportError(400, 'board is too small in frame'),
    );
    expect(tooSmall.blocking).toBe(false);
    expect(tooSmall.kind).toBe('board_too_small');

    const missing = classifyCalibrationCaptureError(
      new TransportError(400, 'calibration target not detected'),
    );
    expect(missing.blocking).toBe(false);
    expect(missing.kind).toBe('board_missing');

    // Blocking faults: Match Lock (423), network disconnect (0), server 500, stale frame, resolution mismatch
    const locked = classifyCalibrationCaptureError(
      new TransportError(423, 'Match Lock active', true),
    );
    expect(locked.blocking).toBe(true);

    const netFail = classifyCalibrationCaptureError(
      new TransportError(0, 'Failed to fetch'),
    );
    expect(netFail.blocking).toBe(true);

    const serverErr = classifyCalibrationCaptureError(
      new TransportError(500, 'Internal error'),
    );
    expect(serverErr.blocking).toBe(true);

    const stale = classifyCalibrationCaptureError(
      new TransportError(400, 'camera frame is stale'),
    );
    expect(stale.blocking).toBe(true);

    const resMismatch = classifyCalibrationCaptureError(
      new TransportError(400, 'frame resolution does not match calibration session'),
    );
    expect(resMismatch.blocking).toBe(true);
  });

  it('formats concise active board summaries and live detection metrics across all 5 board types', () => {
    expect(
      formatActiveBoardSummary(
        {
          board_type: 'checkerboard',
          cols: 9,
          rows: 6,
          tag_size_m: 0.024,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
        },
        'checkerboard',
      ),
    ).toBe('Checkerboard 9×6');
    expect(formatActiveBoardSummary(undefined, 'single_tag')).toBe('Single AprilTag');

    expect(
      formatLiveDetectionMetric({
        detected: false,
        boardType: 'checkerboard',
        matchedTags: 0,
        matchedCorners: 0,
        expectedCorners: 54,
      }),
    ).toBe('—');
    expect(
      formatLiveDetectionMetric({
        detected: true,
        boardType: 'checkerboard',
        matchedTags: 0,
        matchedCorners: 54,
        expectedCorners: 54,
      }),
    ).toBe('54/54 corners');
    expect(
      formatLiveDetectionMetric({
        detected: true,
        boardType: 'charuco',
        matchedTags: 22,
        matchedCorners: 36,
      }),
    ).toBe('22 markers · 36 corners');
    expect(
      formatLiveDetectionMetric({
        detected: true,
        boardType: 'asymmetric_circles',
        matchedTags: 0,
        matchedCorners: 44,
        expectedCorners: 44,
      }),
    ).toBe('44/44 centers');
    expect(
      formatLiveDetectionMetric({
        detected: true,
        boardType: 'aprilgrid',
        matchedTags: 12,
        matchedCorners: 48,
      }),
    ).toBe('12 tags · 48 corners');
  });
});
