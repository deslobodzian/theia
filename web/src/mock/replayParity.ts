import {
  getArucoDictionary,
  isArucoDictionaryId,
} from '../components/arucoDictionaries';
import {
  DEFAULT_CIRCLES_DIAMETER_RATIO,
  MAX_CIRCLES_DIAMETER_RATIO,
  MIN_CIRCLES_DIAMETER_RATIO,
} from '../components/asymmetricCirclesSvg';
import {TransportError} from '../protocol/visionClient';
import {
  clampCpuThreads,
  clampDecisionMargin,
  clampMaxHamming,
  clampMinTagPx,
  clampQuadDecimate,
  clampQuadSigmaPx,
  DEFAULT_CHARUCO_COLS,
  DEFAULT_CHARUCO_ROWS,
  DEFAULT_CHARUCO_SQUARE_SIZE_M,
  DEFAULT_CHECKERBOARD_COLS,
  DEFAULT_CHECKERBOARD_ROWS,
  DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
  DEFAULT_CIRCLES_COLS,
  DEFAULT_CIRCLES_DIAMETER_M,
  DEFAULT_CIRCLES_ROWS,
  DEFAULT_CIRCLES_SPACING_M,
  DEFAULT_HIGH_AMBIGUITY_WARN,
  DEFAULT_MAX_REPROJ_ERROR_PX,
  DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
  DEFAULT_MAX_TAG_RANGE_M,
  DEFAULT_SINGLE_TAG_TRUST_SCALE,
  GOOD_CALIBRATION_RMS_PX,
  MAX_CHARUCO_DIM,
  MAX_CHARUCO_MARKER_RATIO,
  MAX_CHARUCO_SQUARE_SIZE_M,
  MAX_CHECKERBOARD_DIM,
  MAX_CHECKERBOARD_SQUARE_SIZE_M,
  MAX_CIRCLES_COLS,
  MAX_CIRCLES_ROWS,
  MAX_CIRCLES_SPACING_M,
  MAX_HIGH_AMBIGUITY_WARN,
  MAX_IMAGE_DIMENSION_PX,
  MAX_MAX_REPROJ_ERROR_PX,
  MAX_MAX_TAG_RANGE_M,
  MAX_SINGLE_TAG_AMBIGUITY,
  MAX_SINGLE_TAG_TRUST_SCALE,
  MIN_CHARUCO_DIM,
  MIN_CHARUCO_SQUARE_SIZE_M,
  MIN_CHECKERBOARD_DIM,
  MIN_CHECKERBOARD_SQUARE_SIZE_M,
  MIN_CIRCLES_COLS,
  MIN_CIRCLES_ROWS,
  MIN_CIRCLES_SPACING_M,
  MIN_HIGH_AMBIGUITY_WARN,
  MIN_MAX_REPROJ_ERROR_PX,
  MIN_MAX_TAG_RANGE_M,
  MIN_SINGLE_TAG_AMBIGUITY,
  MIN_SINGLE_TAG_TRUST_SCALE,
  POOR_CALIBRATION_RMS_PX,
  UNKNOWN_REPROJ_ERROR_PX,
  type ArucoDictionaryId,
  type CalibrationBoardSpec,
  type CalibrationBoardType,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationQuality,
  type CalibrationStartRequest,
  type CameraCalibrationEntry,
  type DetectorSettings,
  type DistortionModel,
  type PipelineStageSpec,
} from '../types';

const HTTP_STATUS_BAD_REQUEST = 400;

// IEEE-754 binary64 bit-layout constants for exact %.9f round-half-to-even formatting
// (matches C++ std::snprintf("%.9f", clean_zero(v)) in core/field_layout.cc).
const CANONICAL_DECIMAL_PLACES = 9;
const CANONICAL_POW5_SCALE = 1_953_125n; // 5^9, since 10^9 = 5^9 * 2^9
const FLOAT64_BYTE_LENGTH = 8;
const IEEE754_SIGN_SHIFT = 63n;
const IEEE754_EXP_SHIFT = 52n;
const IEEE754_EXP_MASK = 0x7ffn;
const IEEE754_FRAC_MASK = 0xfffffffffffffn;
const IEEE754_IMPLICIT_BIT = 1n << 52n;
const IEEE754_EXP_BIAS = 1023;
const IEEE754_MANTISSA_BITS = 52;
const IEEE754_SUBNORMAL_EXP2 = 1 - IEEE754_EXP_BIAS - IEEE754_MANTISSA_BITS; // -1074
const IEEE754_NORMAL_EXP2_OFFSET = IEEE754_EXP_BIAS + IEEE754_MANTISSA_BITS; // 1075

const FLOAT64_SCRATCH_BUF = new ArrayBuffer(FLOAT64_BYTE_LENGTH);
const FLOAT64_SCRATCH_VIEW = new DataView(FLOAT64_SCRATCH_BUF);

// Camera calibration import validation bounds (matches core/persistence.cc).
const CAMERA_MATRIX_DIM = 3;
const CAMERA_MATRIX_ELEMS = CAMERA_MATRIX_DIM * CAMERA_MATRIX_DIM;
const CAMERA_MATRIX_SKEW_TOL = 1e-3;
const CAMERA_MATRIX_ZERO_TOL = 1e-6;
const ZERO_DIST_COEFF_TOL = 1e-12;
const MIN_FOCAL_LENGTH_RATIO = 0.15;
const MAX_FOCAL_LENGTH_RATIO = 10.0;
const PRINCIPAL_POINT_MARGIN_RATIO = 0.25;
const FISHEYE_DIST_COEFF_COUNT = 4;
const VALID_BROWN_CONRADY_COEFF_COUNTS = new Set([4, 5, 8]);
const FISHEYE_MONOTONE_STEPS = 8;
const FISHEYE_MAX_PROBE_THETA_RAD = Math.PI * 0.45;
const MIN_DISTORTION_JACOBIAN_DET = 0.05;

const UNKNOWN_RMS_IMPORT_WARNING =
  'Imported calibration has unknown RMS reprojection error; verify accuracy before competition';

// Replay calibration start defaults & synthetic checkerboard preview geometry constants.
const DEFAULT_APRILGRID_COLS = 6;
const DEFAULT_APRILGRID_ROWS = 4;
const MIN_APRILGRID_DIM = 1;
const MAX_APRILGRID_DIM = 20;
const DEFAULT_APRILGRID_TAG_SIZE_M = 0.04;
const MIN_APRILGRID_TAG_SIZE_M = 0.01;
const MAX_APRILGRID_TAG_SIZE_M = 1.0;
const DEFAULT_APRILGRID_SPACING_RATIO = 0.3;
const MIN_APRILGRID_SPACING_RATIO = 0.05;
const MAX_APRILGRID_SPACING_RATIO = 2.0;
const DEFAULT_APRILGRID_FIRST_TAG_ID = 0;
const DEFAULT_CHARUCO_MARKER_RATIO = 0.75;
const DEFAULT_CHARUCO_DICT: ArucoDictionaryId = '5x5_100';
const CALIBRATION_RATIO_TOLERANCE = 1e-9;
const CHARUCO_PARTIAL_MIN_INNER_COLS = 4;
const CHARUCO_PARTIAL_MIN_INNER_ROWS = 3;
const CHARUCO_PARTIAL_OMIT_COL_EDGE = 2; // Omit top-right 2 corners in synthetic ChArUco preview to exercise partial-occlusion rendering
const CHARUCO_SYNTH_MARKER_KEEP_RATIO = 0.85;

const SYNTH_CB_SPAN_RATIO = 0.56;
const SYNTH_CB_DRIFT_X_RATIO = 0.04;
const SYNTH_CB_DRIFT_Y_RATIO = 0.03;
const SYNTH_CB_YAW_AMP_RAD = 0.08;
const SYNTH_CB_PERSP_STRENGTH = 0.12;
const SYNTH_CB_MIN_PERSP_DEPTH = 0.6;
const SYNTH_CB_BORDER_MARGIN_PX = 8;
const SYNTH_CB_DRIFT_X_FREQ = 0.65;
const SYNTH_CB_DRIFT_Y_FREQ = 0.5;
const SYNTH_CB_YAW_FREQ = 0.7;
const SYNTH_CB_TILT_X_FREQ = 0.9;
const SYNTH_CB_TILT_Y_FREQ = 0.55;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

export function cleanZero(v: number): number {
  if (!Number.isFinite(v)) return 0.0;
  return v === 0.0 ? 0.0 : v;
}

/**
 * Formats an IEEE-754 binary64 double with exact round-half-to-even ("banker's rounding")
 * to 9 fractional digits, matching C++ std::snprintf("%.9f", clean_zero(v)) in
 * core/field_layout.cc (unlike JS Number.prototype.toFixed(9), which rounds ties away from zero).
 */
export function formatCanonicalDouble(v: number): string {
  const clean = cleanZero(v);
  FLOAT64_SCRATCH_VIEW.setFloat64(0, clean, false);
  const bits = FLOAT64_SCRATCH_VIEW.getBigUint64(0, false);
  const negative = (bits >> IEEE754_SIGN_SHIFT) !== 0n;
  const expBits = Number((bits >> IEEE754_EXP_SHIFT) & IEEE754_EXP_MASK);
  const fracBits = bits & IEEE754_FRAC_MASK;

  if (expBits === 0 && fracBits === 0n) {
    return '0.000000000';
  }

  const mantissa = expBits === 0 ? fracBits : IEEE754_IMPLICIT_BIT | fracBits;
  const exp2 =
    expBits === 0 ? IEEE754_SUBNORMAL_EXP2 : expBits - IEEE754_NORMAL_EXP2_OFFSET;
  const shift = exp2 + CANONICAL_DECIMAL_PLACES;
  const numerator = mantissa * CANONICAL_POW5_SCALE;

  let scaled: bigint;
  if (shift >= 0) {
    scaled = numerator << BigInt(shift);
  } else {
    const rightShift = BigInt(-shift);
    const quotient = numerator >> rightShift;
    const remainder = numerator - (quotient << rightShift);
    const half = 1n << (rightShift - 1n);
    const roundUp =
      remainder > half || (remainder === half && (quotient & 1n) === 1n);
    scaled = roundUp ? quotient + 1n : quotient;
  }

  const digits = scaled.toString().padStart(CANONICAL_DECIMAL_PLACES + 1, '0');
  const splitIdx = digits.length - CANONICAL_DECIMAL_PLACES;
  return `${negative ? '-' : ''}${digits.slice(0, splitIdx)}.${digits.slice(splitIdx)}`;
}

/**
 * Matches vision::IsPoorCalibrationQuality in core/persistence.cc.
 * "Unknown" records (reproj_error_px < 0) are allowed with a UI warning badge.
 */
export function isPoorCalibrationRecord(
  rec: Pick<
    CameraCalibrationEntry,
    'quality_label' | 'reproj_error_px' | 'held_out_reproj_error_px'
  >,
): boolean {
  const rawLabel = rec.quality_label as string;
  if (rawLabel === 'Poor' || rawLabel === 'Uncalibrated') {
    return true;
  }
  if (
    typeof rec.reproj_error_px === 'number' &&
    Number.isFinite(rec.reproj_error_px) &&
    rec.reproj_error_px >= POOR_CALIBRATION_RMS_PX
  ) {
    return true;
  }
  if (
    typeof rec.held_out_reproj_error_px === 'number' &&
    Number.isFinite(rec.held_out_reproj_error_px) &&
    rec.held_out_reproj_error_px >= POOR_CALIBRATION_RMS_PX
  ) {
    return true;
  }
  return false;
}

function badRequest(message: string): never {
  throw new TransportError(HTTP_STATUS_BAD_REQUEST, message, false);
}

function parseStrictImageDim(v: unknown, label: string): number {
  if (
    typeof v !== 'number' ||
    !Number.isInteger(v) ||
    v <= 0 ||
    v > MAX_IMAGE_DIMENSION_PX
  ) {
    badRequest(`${label} must be an integer in [1, ${MAX_IMAGE_DIMENSION_PX}].`);
  }
  return v;
}

function parseCameraMatrix3x3(
  mat: unknown,
  fieldName: string,
): {fx: number; fy: number; cx: number; cy: number} {
  if (!isPlainObject(mat)) {
    badRequest(`${fieldName} must be a JSON object.`);
  }
  if (
    typeof mat.rows !== 'number' ||
    !Number.isInteger(mat.rows) ||
    typeof mat.cols !== 'number' ||
    !Number.isInteger(mat.cols) ||
    mat.rows !== CAMERA_MATRIX_DIM ||
    mat.cols !== CAMERA_MATRIX_DIM
  ) {
    badRequest(`${fieldName} must have rows=3 and cols=3.`);
  }
  if (!Array.isArray(mat.data) || mat.data.length !== CAMERA_MATRIX_ELEMS) {
    badRequest(`${fieldName}.data must be a 9-element array.`);
  }
  const d: number[] = [];
  for (let i = 0; i < CAMERA_MATRIX_ELEMS; i++) {
    const val = mat.data[i];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      badRequest(`${fieldName}.data contains a non-finite value.`);
    }
    d.push(val);
  }
  if (!(d[0] > 0) || !(d[4] > 0)) {
    badRequest(`${fieldName} fx and fy must be positive.`);
  }
  if (
    Math.abs(d[1]) > CAMERA_MATRIX_SKEW_TOL ||
    Math.abs(d[3]) > CAMERA_MATRIX_ZERO_TOL ||
    Math.abs(d[6]) > CAMERA_MATRIX_ZERO_TOL ||
    Math.abs(d[7]) > CAMERA_MATRIX_ZERO_TOL ||
    Math.abs(d[8] - 1.0) > CAMERA_MATRIX_SKEW_TOL
  ) {
    badRequest(
      `${fieldName} must be a standard pinhole intrinsic matrix [fx,0,cx; 0,fy,cy; 0,0,1].`,
    );
  }
  return {fx: d[0], fy: d[4], cx: d[2], cy: d[5]};
}

function parseDistCoeffsVector(vec: unknown, fieldName: string): number[] {
  if (!isPlainObject(vec)) {
    badRequest(`${fieldName} must be a JSON object.`);
  }
  if (!Array.isArray(vec.data)) {
    badRequest(`${fieldName}.data must be an array.`);
  }
  const hasRows = 'rows' in vec && vec.rows !== undefined;
  const hasCols = 'cols' in vec && vec.cols !== undefined;
  if (hasRows || hasCols) {
    if (
      typeof vec.rows !== 'number' ||
      !Number.isInteger(vec.rows) ||
      typeof vec.cols !== 'number' ||
      !Number.isInteger(vec.cols)
    ) {
      badRequest(`${fieldName} rows and cols must be integers.`);
    }
    if (
      vec.rows <= 0 ||
      vec.cols <= 0 ||
      (vec.rows !== 1 && vec.cols !== 1) ||
      vec.rows * vec.cols !== vec.data.length
    ) {
      badRequest(`${fieldName} rows/cols dimensions do not match data length.`);
    }
  }
  const coeffs: number[] = [];
  for (const item of vec.data) {
    if (typeof item !== 'number' || !Number.isFinite(item)) {
      badRequest(`${fieldName}.data contains a non-finite value.`);
    }
    coeffs.push(item);
  }
  return coeffs;
}

function parseOpenCvDistortionModel(raw: unknown): DistortionModel {
  if (raw === undefined) return 'brown_conrady';
  if (typeof raw !== 'string') {
    badRequest('OpenCV calibration distortion_model must be a string.');
  }
  if (raw === 'pinhole' || raw === 'none' || raw === 'None') return 'pinhole';
  if (
    raw === 'brown_conrady' ||
    raw === 'BrownConrady' ||
    raw === 'opencv' ||
    raw === 'plumb_bob' ||
    raw === 'radtan' ||
    raw === 'rational_polynomial'
  ) {
    return 'brown_conrady';
  }
  if (
    raw === 'kannala_brandt' ||
    raw === 'KannalaBrandt' ||
    raw === 'fisheye' ||
    raw === 'equidistant'
  ) {
    return 'kannala_brandt';
  }
  badRequest(`OpenCV calibration unknown distortion_model: ${raw}`);
}

function parsePhotonVisionLensModel(raw: unknown): DistortionModel {
  if (raw === undefined) return 'brown_conrady';
  if (typeof raw !== 'string') {
    badRequest('PhotonVision lensModel must be a string.');
  }
  const lm = raw.toLowerCase();
  if (
    lm === 'lensmodel_opencv_fisheye' ||
    lm === 'opencv_fisheye' ||
    lm === 'fisheye' ||
    lm === 'kannala_brandt' ||
    lm === 'equidistant'
  ) {
    return 'kannala_brandt';
  }
  if (
    lm === 'lensmodel_opencv' ||
    lm === 'opencv' ||
    lm === 'brown_conrady' ||
    lm === 'plumb_bob'
  ) {
    return 'brown_conrady';
  }
  if (lm === 'pinhole' || lm === 'none') {
    return 'pinhole';
  }
  badRequest(`PhotonVision unknown lensModel: ${raw}`);
}

function validateDistCoeffsForModel(
  model: DistortionModel,
  coeffs: readonly number[],
): DistortionModel {
  if (model === 'kannala_brandt') {
    if (coeffs.length !== FISHEYE_DIST_COEFF_COUNT) {
      badRequest(
        'Kannala-Brandt fisheye distortion requires exactly 4 coefficients (k1..k4).',
      );
    }
    // Check fisheye radial polynomial monotonicity: d/dtheta(theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9) > 0.05
    // (matches ValidateNonFoldingCameraModel in core/persistence.cc).
    for (let s = 1; s <= FISHEYE_MONOTONE_STEPS; s++) {
      const theta = FISHEYE_MAX_PROBE_THETA_RAD * (s / FISHEYE_MONOTONE_STEPS);
      const t2 = theta * theta;
      const t4 = t2 * t2;
      const t6 = t4 * t2;
      const t8 = t4 * t4;
      const dthetaD =
        1.0 +
        3.0 * coeffs[0] * t2 +
        5.0 * coeffs[1] * t4 +
        7.0 * coeffs[2] * t6 +
        9.0 * coeffs[3] * t8;
      if (!Number.isFinite(dthetaD) || dthetaD <= MIN_DISTORTION_JACOBIAN_DET) {
        badRequest('Kannala-Brandt fisheye model folds inside FOV.');
      }
    }
    return 'kannala_brandt';
  }
  if (model === 'pinhole') {
    if (coeffs.length > 0 && !VALID_BROWN_CONRADY_COEFF_COUNTS.has(coeffs.length)) {
      badRequest('Invalid pinhole dist_coeffs length.');
    }
    for (const c of coeffs) {
      if (Math.abs(c) > ZERO_DIST_COEFF_TOL) {
        badRequest(
          'Pinhole distortion_model cannot have non-zero distortion coefficients.',
        );
      }
    }
    return 'pinhole';
  }
  // brown_conrady
  if (coeffs.length === 0) {
    return 'pinhole';
  }
  if (!VALID_BROWN_CONRADY_COEFF_COUNTS.has(coeffs.length)) {
    badRequest('Brown-Conrady distortion requires 4, 5, or 8 coefficients.');
  }
  return 'brown_conrady';
}

function validateIntrinsicsPlausibility(
  width: number,
  height: number,
  fx: number,
  fy: number,
  cx: number,
  cy: number,
): void {
  if (
    fx < MIN_FOCAL_LENGTH_RATIO * width ||
    fx > MAX_FOCAL_LENGTH_RATIO * width ||
    fy < MIN_FOCAL_LENGTH_RATIO * height ||
    fy > MAX_FOCAL_LENGTH_RATIO * height
  ) {
    badRequest('Focal length out of physically plausible bounds.');
  }
  if (
    cx < -PRINCIPAL_POINT_MARGIN_RATIO * width ||
    cx > (1.0 + PRINCIPAL_POINT_MARGIN_RATIO) * width ||
    cy < -PRINCIPAL_POINT_MARGIN_RATIO * height ||
    cy > (1.0 + PRINCIPAL_POINT_MARGIN_RATIO) * height
  ) {
    badRequest('Principal point outside plausible bounds.');
  }
}

function parseImportRms(
  j: Record<string, unknown>,
  key: 'reproj_error_px' | 'calRMSE',
  formatLabel: string,
): {reprojErrorPx: number; quality: CalibrationQuality; qualityWarning?: string} {
  if (!(key in j) || j[key] === undefined) {
    return {
      reprojErrorPx: UNKNOWN_REPROJ_ERROR_PX,
      quality: 'Unknown',
      qualityWarning: UNKNOWN_RMS_IMPORT_WARNING,
    };
  }
  const raw = j[key];
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0) {
    badRequest(`${formatLabel} ${key} must be a finite non-negative number.`);
  }
  if (raw >= POOR_CALIBRATION_RMS_PX) {
    badRequest(
      `${formatLabel} calibration quality is Poor (${key}=${raw.toFixed(3)} >= ${POOR_CALIBRATION_RMS_PX.toFixed(2)} px); refusing to import poor calibration.`,
    );
  }
  const quality: CalibrationQuality =
    raw < GOOD_CALIBRATION_RMS_PX ? 'Good' : 'Fair';
  return {reprojErrorPx: raw, quality};
}

export interface ValidatedCalibrationImport {
  resKey: string;
  record: CameraCalibrationEntry;
  qualityWarning?: string;
}

function parseSingleCalibrationFormat(
  fmt: CalibrationIoFormat,
  j: Record<string, unknown>,
): ValidatedCalibrationImport {
  let width: number;
  let height: number;
  let intrinsics: {fx: number; fy: number; cx: number; cy: number};
  let distCoeffs: number[];
  let model: DistortionModel;
  let rmsResult: {
    reprojErrorPx: number;
    quality: CalibrationQuality;
    qualityWarning?: string;
  };

  if (fmt === 'photonvision') {
    if (!isPlainObject(j.resolution)) {
      badRequest('PhotonVision calibration missing resolution object.');
    }
    width = parseStrictImageDim(j.resolution.width, 'PhotonVision resolution.width');
    height = parseStrictImageDim(j.resolution.height, 'PhotonVision resolution.height');
    if (!('cameraIntrinsics' in j)) {
      badRequest('PhotonVision calibration missing cameraIntrinsics.');
    }
    intrinsics = parseCameraMatrix3x3(j.cameraIntrinsics, 'cameraIntrinsics');
    if (!('distCoeffs' in j)) {
      badRequest('PhotonVision calibration missing distCoeffs.');
    }
    distCoeffs = parseDistCoeffsVector(j.distCoeffs, 'distCoeffs');
    model = parsePhotonVisionLensModel(j.lensModel);
    model = validateDistCoeffsForModel(model, distCoeffs);
    validateIntrinsicsPlausibility(
      width,
      height,
      intrinsics.fx,
      intrinsics.fy,
      intrinsics.cx,
      intrinsics.cy,
    );
    rmsResult = parseImportRms(j, 'calRMSE', 'PhotonVision');
  } else {
    width = parseStrictImageDim(j.image_width, 'OpenCV image_width');
    height = parseStrictImageDim(j.image_height, 'OpenCV image_height');
    if (!('camera_matrix' in j)) {
      badRequest('OpenCV calibration missing camera_matrix.');
    }
    intrinsics = parseCameraMatrix3x3(j.camera_matrix, 'camera_matrix');
    if (!('dist_coeffs' in j)) {
      badRequest('OpenCV calibration missing dist_coeffs.');
    }
    distCoeffs = parseDistCoeffsVector(j.dist_coeffs, 'dist_coeffs');
    model = parseOpenCvDistortionModel(j.distortion_model);
    model = validateDistCoeffsForModel(model, distCoeffs);
    validateIntrinsicsPlausibility(
      width,
      height,
      intrinsics.fx,
      intrinsics.fy,
      intrinsics.cx,
      intrinsics.cy,
    );
    rmsResult = parseImportRms(j, 'reproj_error_px', 'OpenCV');
  }

  const resKey = `${width}x${height}`;
  const record: CameraCalibrationEntry = {
    width,
    height,
    distortion_model: model,
    fx: intrinsics.fx,
    fy: intrinsics.fy,
    cx: intrinsics.cx,
    cy: intrinsics.cy,
    reproj_error_px: rmsResult.reprojErrorPx,
    held_out_reproj_error_px: UNKNOWN_REPROJ_ERROR_PX,
    max_corner_uncertainty_px: 0,
    fx_uncertainty_px: 0,
    fy_uncertainty_px: 0,
    cx_uncertainty_px: 0,
    cy_uncertainty_px: 0,
    quality_label: rmsResult.quality,
    timestamp_iso: new Date().toISOString(),
    imported: true,
  };
  return {resKey, record, qualityWarning: rmsResult.qualityWarning};
}

/**
 * Validates and imports an OpenCV or PhotonVision calibration JSON object,
 * mirroring core/persistence.cc & server/vision_server.cc fail-closed rules.
 */
export function parseAndValidateCalibrationImport(
  format: CalibrationImportFormat,
  data: unknown,
): ValidatedCalibrationImport {
  if (format !== 'auto' && format !== 'opencv' && format !== 'photonvision') {
    badRequest(
      "Unsupported calibration import format; expected 'opencv', 'photonvision', or 'auto'.",
    );
  }
  if (!isPlainObject(data)) {
    badRequest('Calibration JSON must be an object.');
  }
  if (format === 'opencv' || format === 'photonvision') {
    return parseSingleCalibrationFormat(format, data);
  }
  if (
    'cameraIntrinsics' in data ||
    'distCoeffs' in data ||
    'resolution' in data ||
    'lensModel' in data
  ) {
    return parseSingleCalibrationFormat('photonvision', data);
  }
  if (
    'camera_matrix' in data ||
    'dist_coeffs' in data ||
    'image_width' in data
  ) {
    return parseSingleCalibrationFormat('opencv', data);
  }
  try {
    return parseSingleCalibrationFormat('opencv', data);
  } catch (openCvErr) {
    try {
      return parseSingleCalibrationFormat('photonvision', data);
    } catch (pvErr) {
      const m1 = openCvErr instanceof Error ? openCvErr.message : String(openCvErr);
      const m2 = pvErr instanceof Error ? pvErr.message : String(pvErr);
      badRequest(`${m1}; ${m2}`);
    }
  }
}

function requireFiniteDetectorNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    badRequest(`detector.${field} must be a finite number.`);
  }
  return value;
}

function requireBoundedDetectorNumber(
  value: unknown,
  field: string,
  min: number,
  max: number,
): number {
  const num = requireFiniteDetectorNumber(value, field);
  if (num < min || num > max) {
    badRequest(`detector.${field} must be within [${min}, ${max}].`);
  }
  return num;
}

/**
 * Applies a partial DetectorSettings patch with the exact clamping, fail-closed
 * range validation, and enum normalization rules of vision::DetectorSettings::ApplyJsonPatch.
 */
export function applyDetectorSettingsPatch(
  current: DetectorSettings,
  patch: Partial<DetectorSettings>,
): DetectorSettings {
  const next: DetectorSettings = {...current};
  if (patch.backend !== undefined) {
    next.backend = String(patch.backend);
  }
  if (patch.family !== undefined) {
    next.family = String(patch.family);
  }
  if (patch.quad_decimate !== undefined) {
    next.quad_decimate = clampQuadDecimate(
      requireFiniteDetectorNumber(patch.quad_decimate, 'quad_decimate'),
    );
  }
  if (patch.quad_sigma !== undefined) {
    next.quad_sigma = clampQuadSigmaPx(
      requireFiniteDetectorNumber(patch.quad_sigma, 'quad_sigma'),
    );
  }
  if (patch.cpu_threads !== undefined) {
    next.cpu_threads = clampCpuThreads(
      requireFiniteDetectorNumber(patch.cpu_threads, 'cpu_threads'),
    );
  }
  if (patch.refine_edges !== undefined) {
    next.refine_edges = Boolean(patch.refine_edges);
  }
  if (patch.refine_photometric_interior !== undefined) {
    next.refine_photometric_interior = Boolean(patch.refine_photometric_interior);
  }
  if (patch.allow_contiguous_3bit !== undefined) {
    next.allow_contiguous_3bit = Boolean(patch.allow_contiguous_3bit);
  }
  if (patch.max_hamming !== undefined) {
    next.max_hamming = clampMaxHamming(
      requireFiniteDetectorNumber(patch.max_hamming, 'max_hamming'),
    );
  }
  if (patch.min_decision_margin !== undefined) {
    next.min_decision_margin = clampDecisionMargin(
      requireFiniteDetectorNumber(patch.min_decision_margin, 'min_decision_margin'),
    );
  }
  if (patch.min_tag_px !== undefined) {
    next.min_tag_px = clampMinTagPx(
      requireFiniteDetectorNumber(patch.min_tag_px, 'min_tag_px'),
    );
  }
  if (patch.gpu_pipeline_mode !== undefined) {
    next.gpu_pipeline_mode = patch.gpu_pipeline_mode === 'dense' ? 'dense' : 'sparse';
  }
  if (patch.gpu_roi_mode !== undefined) {
    if (
      patch.gpu_roi_mode === 'disabled' ||
      patch.gpu_roi_mode === 'direct_esm' ||
      patch.gpu_roi_mode === 'temporal'
    ) {
      next.gpu_roi_mode = patch.gpu_roi_mode;
    } else {
      next.gpu_roi_mode = 'auto_tile';
    }
  }
  if (patch.max_single_tag_ambiguity !== undefined) {
    next.max_single_tag_ambiguity = requireBoundedDetectorNumber(
      patch.max_single_tag_ambiguity,
      'max_single_tag_ambiguity',
      MIN_SINGLE_TAG_AMBIGUITY,
      MAX_SINGLE_TAG_AMBIGUITY,
    );
  }
  if (patch.high_ambiguity_warning_threshold !== undefined) {
    next.high_ambiguity_warning_threshold = requireBoundedDetectorNumber(
      patch.high_ambiguity_warning_threshold,
      'high_ambiguity_warning_threshold',
      MIN_HIGH_AMBIGUITY_WARN,
      MAX_HIGH_AMBIGUITY_WARN,
    );
  }
  if (patch.reject_single_tag_poses !== undefined) {
    if (typeof patch.reject_single_tag_poses !== 'boolean') {
      badRequest('detector.reject_single_tag_poses must be a boolean.');
    }
    next.reject_single_tag_poses = patch.reject_single_tag_poses;
  }
  if (patch.single_tag_trust_scale !== undefined) {
    next.single_tag_trust_scale = requireBoundedDetectorNumber(
      patch.single_tag_trust_scale,
      'single_tag_trust_scale',
      MIN_SINGLE_TAG_TRUST_SCALE,
      MAX_SINGLE_TAG_TRUST_SCALE,
    );
  }
  if (patch.max_tag_range_m !== undefined) {
    next.max_tag_range_m = requireBoundedDetectorNumber(
      patch.max_tag_range_m,
      'max_tag_range_m',
      MIN_MAX_TAG_RANGE_M,
      MAX_MAX_TAG_RANGE_M,
    );
  }
  if (patch.max_reproj_error_px !== undefined) {
    next.max_reproj_error_px = requireBoundedDetectorNumber(
      patch.max_reproj_error_px,
      'max_reproj_error_px',
      MIN_MAX_REPROJ_ERROR_PX,
      MAX_MAX_REPROJ_ERROR_PX,
    );
  }
  return next;
}

/**
 * Resolves effective AprilTag pose-validation & single-tag trust settings
 * by layering the first enabled `apriltag` stage's config on top of `base`
 * (matches vision::EffectiveAprilTagDetectorSettings in core/persistence.cc).
 */
export function resolveReplayEffectiveAprilTagDetector(
  base: DetectorSettings,
  stages?: readonly PipelineStageSpec[],
): DetectorSettings {
  const defaulted: DetectorSettings = {
    ...base,
    max_single_tag_ambiguity:
      base.max_single_tag_ambiguity ?? DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
    high_ambiguity_warning_threshold:
      base.high_ambiguity_warning_threshold ?? DEFAULT_HIGH_AMBIGUITY_WARN,
    reject_single_tag_poses: Boolean(base.reject_single_tag_poses),
    single_tag_trust_scale:
      base.single_tag_trust_scale ?? DEFAULT_SINGLE_TAG_TRUST_SCALE,
    max_tag_range_m: base.max_tag_range_m ?? DEFAULT_MAX_TAG_RANGE_M,
    max_reproj_error_px:
      base.max_reproj_error_px ?? DEFAULT_MAX_REPROJ_ERROR_PX,
  };
  const activeStage = stages?.find((st) => st.enabled && st.kind === 'apriltag');
  if (!activeStage?.config || Object.keys(activeStage.config).length === 0) {
    return defaulted;
  }
  try {
    return applyDetectorSettingsPatch(
      defaulted,
      activeStage.config as Partial<DetectorSettings>,
    );
  } catch {
    return defaulted;
  }
}

export function describeReplayBackend(det: DetectorSettings): string {
  if (det.backend === 'cpu') {
    return 'CPU AprilTag 3';
  }
  if (det.backend === 'esm' || (det.backend === 'auto' && det.gpu_roi_mode === 'direct_esm')) {
    return 'Apple Metal GPU (Direct ESM)';
  }
  if (det.backend === 'sparse' || (det.backend === 'auto' && det.gpu_pipeline_mode === 'sparse')) {
    return 'Apple Metal GPU (Sparse)';
  }
  return 'Apple Metal GPU (Dense)';
}

/**
 * Validates and normalizes POST /calibrate/start options with fail-closed server parity
 * for AprilGrid, Checkerboard, ChArUco, Asymmetric Circles Grid, and Single AprilTag targets.
 */
export function parseAndValidateCalibrationStart(
  opts?: CalibrationStartRequest,
): {boardSpec: CalibrationBoardSpec; distortionModel: DistortionModel} {
  const rawBoardType: unknown = opts?.board_type ?? 'aprilgrid';
  if (
    rawBoardType !== 'aprilgrid' &&
    rawBoardType !== 'checkerboard' &&
    rawBoardType !== 'charuco' &&
    rawBoardType !== 'asymmetric_circles' &&
    rawBoardType !== 'single_tag'
  ) {
    badRequest(
      `Unsupported calibration board_type "${String(rawBoardType)}"; expected 'aprilgrid', 'checkerboard', 'charuco', 'asymmetric_circles', or 'single_tag'.`,
    );
  }
  const boardType: CalibrationBoardType = rawBoardType;

  const rawDist: unknown = opts?.distortion_model ?? 'brown_conrady';
  if (
    rawDist !== 'pinhole' &&
    rawDist !== 'brown_conrady' &&
    rawDist !== 'kannala_brandt'
  ) {
    badRequest(
      `Unsupported distortion_model "${String(rawDist)}"; expected 'pinhole', 'brown_conrady', or 'kannala_brandt'.`,
    );
  }
  const distortionModel: DistortionModel = rawDist;

  if (boardType === 'checkerboard') {
    const cols = opts?.cols ?? DEFAULT_CHECKERBOARD_COLS;
    const rows = opts?.rows ?? DEFAULT_CHECKERBOARD_ROWS;
    const squareSizeM =
      opts?.square_size_m ?? opts?.tag_size_m ?? DEFAULT_CHECKERBOARD_SQUARE_SIZE_M;

    if (
      typeof cols !== 'number' ||
      !Number.isInteger(cols) ||
      cols < MIN_CHECKERBOARD_DIM ||
      cols > MAX_CHECKERBOARD_DIM
    ) {
      badRequest(
        `Checkerboard cols must be an integer in [${MIN_CHECKERBOARD_DIM}, ${MAX_CHECKERBOARD_DIM}].`,
      );
    }
    if (
      typeof rows !== 'number' ||
      !Number.isInteger(rows) ||
      rows < MIN_CHECKERBOARD_DIM ||
      rows > MAX_CHECKERBOARD_DIM
    ) {
      badRequest(
        `Checkerboard rows must be an integer in [${MIN_CHECKERBOARD_DIM}, ${MAX_CHECKERBOARD_DIM}].`,
      );
    }
    if (
      typeof squareSizeM !== 'number' ||
      !Number.isFinite(squareSizeM) ||
      squareSizeM < MIN_CHECKERBOARD_SQUARE_SIZE_M ||
      squareSizeM > MAX_CHECKERBOARD_SQUARE_SIZE_M
    ) {
      badRequest(
        `Checkerboard square_size_m must be finite and in [${MIN_CHECKERBOARD_SQUARE_SIZE_M}, ${MAX_CHECKERBOARD_SQUARE_SIZE_M}] m.`,
      );
    }

    return {
      boardSpec: {
        board_type: 'checkerboard',
        cols,
        rows,
        tag_size_m: squareSizeM,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: squareSizeM,
      },
      distortionModel,
    };
  }

  if (boardType === 'charuco') {
    const cols = opts?.cols ?? DEFAULT_CHARUCO_COLS;
    const rows = opts?.rows ?? DEFAULT_CHARUCO_ROWS;
    const squareSizeM = opts?.square_size_m ?? DEFAULT_CHARUCO_SQUARE_SIZE_M;

    if (
      typeof cols !== 'number' ||
      !Number.isInteger(cols) ||
      cols < MIN_CHARUCO_DIM ||
      cols > MAX_CHARUCO_DIM
    ) {
      badRequest(
        `ChArUco cols must be an integer in [${MIN_CHARUCO_DIM}, ${MAX_CHARUCO_DIM}].`,
      );
    }
    if (
      typeof rows !== 'number' ||
      !Number.isInteger(rows) ||
      rows < MIN_CHARUCO_DIM ||
      rows > MAX_CHARUCO_DIM
    ) {
      badRequest(
        `ChArUco rows must be an integer in [${MIN_CHARUCO_DIM}, ${MAX_CHARUCO_DIM}].`,
      );
    }
    if (
      typeof squareSizeM !== 'number' ||
      !Number.isFinite(squareSizeM) ||
      squareSizeM < MIN_CHARUCO_SQUARE_SIZE_M ||
      squareSizeM > MAX_CHARUCO_SQUARE_SIZE_M
    ) {
      badRequest(
        `ChArUco square_size_m must be finite and in [${MIN_CHARUCO_SQUARE_SIZE_M}, ${MAX_CHARUCO_SQUARE_SIZE_M}] m.`,
      );
    }

    const markerSizeM =
      opts?.marker_size_m ?? squareSizeM * DEFAULT_CHARUCO_MARKER_RATIO;
    if (
      typeof markerSizeM !== 'number' ||
      !Number.isFinite(markerSizeM) ||
      markerSizeM <= 0 ||
      markerSizeM > squareSizeM * MAX_CHARUCO_MARKER_RATIO + CALIBRATION_RATIO_TOLERANCE
    ) {
      badRequest(
        `ChArUco marker_size_m must be finite and in (0, ${MAX_CHARUCO_MARKER_RATIO} * square_size_m].`,
      );
    }

    const rawDict: unknown = opts?.aruco_dictionary ?? DEFAULT_CHARUCO_DICT;
    if (typeof rawDict !== 'string' || !isArucoDictionaryId(rawDict)) {
      badRequest(`Unsupported ChArUco aruco_dictionary "${String(rawDict)}".`);
    }
    const dict = getArucoDictionary(rawDict);

    const rawLegacy: unknown = opts?.legacy_pattern ?? false;
    if (typeof rawLegacy !== 'boolean') {
      badRequest('ChArUco legacy_pattern must be a boolean.');
    }

    const requiredMarkers = Math.floor((cols * rows) / 2);
    if (requiredMarkers > dict.markerCount) {
      badRequest(
        `ChArUco ${cols}x${rows} requires ${requiredMarkers} markers, exceeding ${dict.opencvName} capacity (${dict.markerCount}).`,
      );
    }

    return {
      boardSpec: {
        board_type: 'charuco',
        cols,
        rows,
        tag_size_m: squareSizeM,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: squareSizeM,
        marker_size_m: markerSizeM,
        aruco_dictionary: rawDict,
        legacy_pattern: rawLegacy,
      },
      distortionModel,
    };
  }

  if (boardType === 'asymmetric_circles') {
    const cols = opts?.cols ?? DEFAULT_CIRCLES_COLS;
    const rows = opts?.rows ?? DEFAULT_CIRCLES_ROWS;
    const spacingM = opts?.spacing_m ?? DEFAULT_CIRCLES_SPACING_M;

    if (
      typeof cols !== 'number' ||
      !Number.isInteger(cols) ||
      cols < MIN_CIRCLES_COLS ||
      cols > MAX_CIRCLES_COLS
    ) {
      badRequest(
        `Asymmetric circles cols must be an integer in [${MIN_CIRCLES_COLS}, ${MAX_CIRCLES_COLS}].`,
      );
    }
    if (
      typeof rows !== 'number' ||
      !Number.isInteger(rows) ||
      rows < MIN_CIRCLES_ROWS ||
      rows > MAX_CIRCLES_ROWS
    ) {
      badRequest(
        `Asymmetric circles rows must be an integer in [${MIN_CIRCLES_ROWS}, ${MAX_CIRCLES_ROWS}].`,
      );
    }
    if (
      typeof spacingM !== 'number' ||
      !Number.isFinite(spacingM) ||
      spacingM < MIN_CIRCLES_SPACING_M ||
      spacingM > MAX_CIRCLES_SPACING_M
    ) {
      badRequest(
        `Asymmetric circles spacing_m must be finite and in [${MIN_CIRCLES_SPACING_M}, ${MAX_CIRCLES_SPACING_M}] m.`,
      );
    }

    const defaultDia =
      opts?.spacing_m === undefined
        ? DEFAULT_CIRCLES_DIAMETER_M
        : spacingM * DEFAULT_CIRCLES_DIAMETER_RATIO;
    const diameterM = opts?.circle_diameter_m ?? defaultDia;
    if (
      typeof diameterM !== 'number' ||
      !Number.isFinite(diameterM) ||
      diameterM < spacingM * MIN_CIRCLES_DIAMETER_RATIO - CALIBRATION_RATIO_TOLERANCE ||
      diameterM > spacingM * MAX_CIRCLES_DIAMETER_RATIO + CALIBRATION_RATIO_TOLERANCE
    ) {
      badRequest(
        `Asymmetric circles circle_diameter_m must be finite and in [${MIN_CIRCLES_DIAMETER_RATIO}, ${MAX_CIRCLES_DIAMETER_RATIO}] * spacing_m.`,
      );
    }

    return {
      boardSpec: {
        board_type: 'asymmetric_circles',
        cols,
        rows,
        tag_size_m: spacingM,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        spacing_m: spacingM,
        circle_diameter_m: diameterM,
      },
      distortionModel,
    };
  }

  const rawCols =
    boardType === 'single_tag' ? 1 : (opts?.cols ?? DEFAULT_APRILGRID_COLS);
  const rawRows =
    boardType === 'single_tag' ? 1 : (opts?.rows ?? DEFAULT_APRILGRID_ROWS);
  const rawTagSize = opts?.tag_size_m ?? DEFAULT_APRILGRID_TAG_SIZE_M;
  const rawSpacing =
    boardType === 'single_tag'
      ? 0
      : (opts?.tag_spacing_ratio ?? DEFAULT_APRILGRID_SPACING_RATIO);
  const rawFirstId = opts?.first_tag_id ?? DEFAULT_APRILGRID_FIRST_TAG_ID;

  if (
    typeof rawCols !== 'number' ||
    !Number.isInteger(rawCols) ||
    rawCols < MIN_APRILGRID_DIM ||
    rawCols > MAX_APRILGRID_DIM
  ) {
    badRequest(
      `Calibration cols must be an integer in [${MIN_APRILGRID_DIM}, ${MAX_APRILGRID_DIM}].`,
    );
  }
  if (
    typeof rawRows !== 'number' ||
    !Number.isInteger(rawRows) ||
    rawRows < MIN_APRILGRID_DIM ||
    rawRows > MAX_APRILGRID_DIM
  ) {
    badRequest(
      `Calibration rows must be an integer in [${MIN_APRILGRID_DIM}, ${MAX_APRILGRID_DIM}].`,
    );
  }
  if (
    typeof rawTagSize !== 'number' ||
    !Number.isFinite(rawTagSize) ||
    rawTagSize < MIN_APRILGRID_TAG_SIZE_M ||
    rawTagSize > MAX_APRILGRID_TAG_SIZE_M
  ) {
    badRequest(
      `Calibration tag_size_m must be finite and in [${MIN_APRILGRID_TAG_SIZE_M}, ${MAX_APRILGRID_TAG_SIZE_M}] m.`,
    );
  }
  if (
    boardType === 'aprilgrid' &&
    (typeof rawSpacing !== 'number' ||
      !Number.isFinite(rawSpacing) ||
      rawSpacing < MIN_APRILGRID_SPACING_RATIO ||
      rawSpacing > MAX_APRILGRID_SPACING_RATIO)
  ) {
    badRequest(
      `Calibration tag_spacing_ratio must be finite and in [${MIN_APRILGRID_SPACING_RATIO}, ${MAX_APRILGRID_SPACING_RATIO}].`,
    );
  }
  if (typeof rawFirstId !== 'number' || !Number.isInteger(rawFirstId) || rawFirstId < 0) {
    badRequest('Calibration first_tag_id must be a non-negative integer.');
  }

  return {
    boardSpec: {
      board_type: boardType,
      cols: rawCols,
      rows: rawRows,
      tag_size_m: rawTagSize,
      tag_spacing_ratio: rawSpacing,
      first_tag_id: rawFirstId,
    },
    distortionModel,
  };
}

/**
 * Generates realistic perspective-projected synthetic inner checkerboard corners in
 * row-major order (r * cols + c) within [0, widthPx] x [0, heightPx] for Replay mode preview.
 */
export function generateSyntheticCheckerboardCorners(
  cols: number,
  rows: number,
  widthPx: number,
  heightPx: number,
  phaseRad = 0,
): [number, number][] {
  if (cols < 1 || rows < 1 || widthPx <= 0 || heightPx <= 0) {
    return [];
  }
  const spanCols = Math.max(1, cols - 1);
  const spanRows = Math.max(1, rows - 1);
  const stepPx = Math.min(
    (widthPx * SYNTH_CB_SPAN_RATIO) / spanCols,
    (heightPx * SYNTH_CB_SPAN_RATIO) / spanRows,
  );
  const halfW = stepPx * spanCols * 0.5;
  const halfH = stepPx * spanRows * 0.5;

  const centerX = widthPx * (0.5 + Math.sin(phaseRad * SYNTH_CB_DRIFT_X_FREQ) * SYNTH_CB_DRIFT_X_RATIO);
  const centerY = heightPx * (0.5 + Math.cos(phaseRad * SYNTH_CB_DRIFT_Y_FREQ) * SYNTH_CB_DRIFT_Y_RATIO);
  const yaw = Math.sin(phaseRad * SYNTH_CB_YAW_FREQ) * SYNTH_CB_YAW_AMP_RAD;
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const tiltX = Math.sin(phaseRad * SYNTH_CB_TILT_X_FREQ) * SYNTH_CB_PERSP_STRENGTH;
  const tiltY = Math.cos(phaseRad * SYNTH_CB_TILT_Y_FREQ) * SYNTH_CB_PERSP_STRENGTH;

  const minX = SYNTH_CB_BORDER_MARGIN_PX;
  const maxX = Math.max(minX, widthPx - SYNTH_CB_BORDER_MARGIN_PX);
  const minY = SYNTH_CB_BORDER_MARGIN_PX;
  const maxY = Math.max(minY, heightPx - SYNTH_CB_BORDER_MARGIN_PX);

  const corners: [number, number][] = [];
  for (let r = 0; r < rows; r++) {
    const vNorm = rows > 1 ? (r / spanRows) * 2 - 1 : 0;
    for (let c = 0; c < cols; c++) {
      const uNorm = cols > 1 ? (c / spanCols) * 2 - 1 : 0;
      const localX = uNorm * halfW;
      const localY = vNorm * halfH;
      const rotX = cosY * localX - sinY * localY;
      const rotY = sinY * localX + cosY * localY;
      const depth = Math.max(
        SYNTH_CB_MIN_PERSP_DEPTH,
        1 + tiltX * uNorm + tiltY * vNorm,
      );
      const u = Math.max(minX, Math.min(maxX, centerX + rotX / depth));
      const v = Math.max(minY, Math.min(maxY, centerY + rotY / depth));
      corners.push([Number(u.toFixed(2)), Number(v.toFixed(2))]);
    }
  }
  return corners;
}

/**
 * Generates realistic synthetic ChArUco inner corners + canonical corner_ids
 * (ir * (squaresX - 1) + ic), intentionally omitting a small corner wedge on larger boards
 * to exercise partial-occlusion live overlay & replay flow.
 */
export function generateSyntheticCharucoPreview(
  squaresX: number,
  squaresY: number,
  widthPx: number,
  heightPx: number,
  phaseRad = 0,
): {
  corners: [number, number][];
  cornerIds: number[];
  matchedMarkers: number;
} {
  const innerCols = squaresX - 1;
  const innerRows = squaresY - 1;
  if (innerCols < 2 || innerRows < 2 || widthPx <= 0 || heightPx <= 0) {
    return {corners: [], cornerIds: [], matchedMarkers: 0};
  }
  const fullCorners = generateSyntheticCheckerboardCorners(
    innerCols,
    innerRows,
    widthPx,
    heightPx,
    phaseRad,
  );
  const omitTopRight =
    innerCols >= CHARUCO_PARTIAL_MIN_INNER_COLS &&
    innerRows >= CHARUCO_PARTIAL_MIN_INNER_ROWS;
  const corners: [number, number][] = [];
  const cornerIds: number[] = [];
  for (let ir = 0; ir < innerRows; ir++) {
    for (let ic = 0; ic < innerCols; ic++) {
      if (omitTopRight && ir === 0 && ic >= innerCols - CHARUCO_PARTIAL_OMIT_COL_EDGE) {
        continue;
      }
      const id = ir * innerCols + ic;
      corners.push(fullCorners[id]);
      cornerIds.push(id);
    }
  }
  const totalMarkers = Math.floor((squaresX * squaresY) / 2);
  const matchedMarkers = Math.max(
    1,
    omitTopRight ? Math.round(totalMarkers * CHARUCO_SYNTH_MARKER_KEEP_RATIO) : totalMarkers,
  );
  return {corners, cornerIds, matchedMarkers};
}

/**
 * Generates realistic perspective-projected synthetic asymmetric circles grid centers in
 * OpenCV CALIB_CB_ASYMMETRIC_GRID staggered row-major order:
 *   x(c, r) = 2 * c + (r % 2),  y(c, r) = r.
 */
export function generateSyntheticCirclesGridCorners(
  cols: number,
  rows: number,
  widthPx: number,
  heightPx: number,
  phaseRad = 0,
): [number, number][] {
  if (cols < 1 || rows < 1 || widthPx <= 0 || heightPx <= 0) {
    return [];
  }
  const maxStepX = Math.max(1, 2 * (cols - 1) + (rows > 1 ? 1 : 0));
  const maxStepY = Math.max(1, rows - 1);
  const stepPx = Math.min(
    (widthPx * SYNTH_CB_SPAN_RATIO) / maxStepX,
    (heightPx * SYNTH_CB_SPAN_RATIO) / maxStepY,
  );
  const halfW = stepPx * maxStepX * 0.5;
  const halfH = stepPx * maxStepY * 0.5;

  const centerX =
    widthPx * (0.5 + Math.sin(phaseRad * SYNTH_CB_DRIFT_X_FREQ) * SYNTH_CB_DRIFT_X_RATIO);
  const centerY =
    heightPx * (0.5 + Math.cos(phaseRad * SYNTH_CB_DRIFT_Y_FREQ) * SYNTH_CB_DRIFT_Y_RATIO);
  const yaw = Math.sin(phaseRad * SYNTH_CB_YAW_FREQ) * SYNTH_CB_YAW_AMP_RAD;
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const tiltX = Math.sin(phaseRad * SYNTH_CB_TILT_X_FREQ) * SYNTH_CB_PERSP_STRENGTH;
  const tiltY = Math.cos(phaseRad * SYNTH_CB_TILT_Y_FREQ) * SYNTH_CB_PERSP_STRENGTH;

  const minX = SYNTH_CB_BORDER_MARGIN_PX;
  const maxX = Math.max(minX, widthPx - SYNTH_CB_BORDER_MARGIN_PX);
  const minY = SYNTH_CB_BORDER_MARGIN_PX;
  const maxY = Math.max(minY, heightPx - SYNTH_CB_BORDER_MARGIN_PX);

  const centers: [number, number][] = [];
  for (let r = 0; r < rows; r++) {
    const vNorm = rows > 1 ? (r / maxStepY) * 2 - 1 : 0;
    for (let c = 0; c < cols; c++) {
      const xStep = 2 * c + (r % 2);
      const uNorm = (xStep / maxStepX) * 2 - 1;
      const localX = uNorm * halfW;
      const localY = vNorm * halfH;
      const rotX = cosY * localX - sinY * localY;
      const rotY = sinY * localX + cosY * localY;
      const depth = Math.max(
        SYNTH_CB_MIN_PERSP_DEPTH,
        1 + tiltX * uNorm + tiltY * vNorm,
      );
      const u = Math.max(minX, Math.min(maxX, centerX + rotX / depth));
      const v = Math.max(minY, Math.min(maxY, centerY + rotY / depth));
      centers.push([Number(u.toFixed(2)), Number(v.toFixed(2))]);
    }
  }
  return centers;
}
