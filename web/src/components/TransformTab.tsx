import {memo, useEffect, useId, useState, type FormEvent} from 'react';
import {
  MAX_EXTRINSIC_TRANSLATION_M,
  RAD_TO_DEG,
  type CameraConfigPatch,
  type CameraExtrinsics,
  type CameraState,
} from '../types';
import {UnsavedChangesBanner} from './CameraFaultBanners';
import {IconXOctagon} from './Icons';
import {RobotMountPreview3D} from './RobotMountPreview3D';
export {MAX_EXTRINSIC_TRANSLATION_M};

// Skip fixed-decimal rounding above this magnitude so extreme raw invalid values display verbatim.
const LARGE_ANGLE_RAW_FORMAT_DEG = 1e12;
const MOUNT_LINEAR_STEP_M = 0.005;
const MOUNT_ANGLE_STEP_DEG = 0.5;

export interface MountInputStrings {
  x_m: string;
  y_m: string;
  z_m: string;
  roll_deg: string;
  pitch_deg: string;
  yaw_deg: string;
}

export type MountInputField = keyof MountInputStrings;

export interface MountInputValidation {
  valid: boolean;
  values: {
    x_m: number;
    y_m: number;
    z_m: number;
    roll_deg: number;
    pitch_deg: number;
    yaw_deg: number;
  } | null;
  errors: Partial<Record<MountInputField, string>>;
}

function formatRawLinear(
  raw: Record<string, unknown> | null | undefined,
  key: string,
): string {
  if (!raw) return '';
  const v = raw[key];
  if (typeof v === 'number') {
    return Number.isFinite(v) ? String(v) : '';
  }
  if (typeof v === 'string') {
    return v.trim();
  }
  return '';
}

function formatConvertedRadToDeg(rad: number): string {
  const deg = rad * RAD_TO_DEG;
  if (!Number.isFinite(deg)) return '';
  return String(
    Math.abs(deg) < LARGE_ANGLE_RAW_FORMAT_DEG ? Number(deg.toFixed(6)) : deg,
  );
}

function formatRawAngleDeg(
  raw: Record<string, unknown> | null | undefined,
  degKey: string,
  radKey: string,
): string {
  if (!raw) return '';
  const deg = raw[degKey];
  if (typeof deg === 'number' && Number.isFinite(deg)) {
    return String(deg);
  }
  if (typeof deg === 'string' && deg.trim() !== '') {
    return deg.trim();
  }
  const rad = raw[radKey];
  if (typeof rad === 'number' && Number.isFinite(rad)) {
    return formatConvertedRadToDeg(rad);
  }
  if (typeof rad === 'string' && rad.trim() !== '') {
    const trimmed = rad.trim();
    const n = Number(trimmed);
    return Number.isFinite(n) ? formatConvertedRadToDeg(n) : trimmed;
  }
  return '';
}

/**
 * Initializes the 6 TransformTab input strings from `camera.extrinsics` when valid,
 * or from `raw_invalid_extrinsics` (never substituting 0.0 for missing fields) when null.
 */
export function initMountInputs(
  extrinsics: CameraExtrinsics | null | undefined,
  rawInvalid?: Record<string, unknown> | null,
): MountInputStrings {
  if (extrinsics) {
    return {
      x_m: Number.isFinite(extrinsics.x_m) ? extrinsics.x_m.toFixed(3) : '',
      y_m: Number.isFinite(extrinsics.y_m) ? extrinsics.y_m.toFixed(3) : '',
      z_m: Number.isFinite(extrinsics.z_m) ? extrinsics.z_m.toFixed(3) : '',
      roll_deg: Number.isFinite(extrinsics.roll_deg)
        ? extrinsics.roll_deg.toFixed(1)
        : '',
      pitch_deg: Number.isFinite(extrinsics.pitch_deg)
        ? extrinsics.pitch_deg.toFixed(1)
        : '',
      yaw_deg: Number.isFinite(extrinsics.yaw_deg)
        ? extrinsics.yaw_deg.toFixed(1)
        : '',
    };
  }
  const raw =
    rawInvalid && typeof rawInvalid === 'object' && !Array.isArray(rawInvalid)
      ? rawInvalid
      : null;
  return {
    x_m: formatRawLinear(raw, 'x_m'),
    y_m: formatRawLinear(raw, 'y_m'),
    z_m: formatRawLinear(raw, 'z_m'),
    roll_deg: formatRawAngleDeg(raw, 'roll_deg', 'roll_rad'),
    pitch_deg: formatRawAngleDeg(raw, 'pitch_deg', 'pitch_rad'),
    yaw_deg: formatRawAngleDeg(raw, 'yaw_deg', 'yaw_rad'),
  };
}

/**
 * Validates that all six mount inputs hold non-empty finite numbers and that
 * translation offsets (x_m, y_m, z_m) are within ±20 m.
 */
export function validateMountInputs(
  inputs: MountInputStrings,
): MountInputValidation {
  const errors: Partial<Record<MountInputField, string>> = {};

  const parseField = (key: MountInputField, maxAbs?: number): number | null => {
    const raw = inputs[key];
    const trimmed = raw.trim();
    if (trimmed === '') {
      errors[key] = 'Required';
      return null;
    }
    const n = Number(trimmed);
    if (!Number.isFinite(n)) {
      errors[key] = 'Must be a finite number';
      return null;
    }
    if (maxAbs !== undefined && Math.abs(n) > maxAbs) {
      errors[key] = `Must be within ±${maxAbs} m`;
      return null;
    }
    return n;
  };

  const x_m = parseField('x_m', MAX_EXTRINSIC_TRANSLATION_M);
  const y_m = parseField('y_m', MAX_EXTRINSIC_TRANSLATION_M);
  const z_m = parseField('z_m', MAX_EXTRINSIC_TRANSLATION_M);
  const roll_deg = parseField('roll_deg');
  const pitch_deg = parseField('pitch_deg');
  const yaw_deg = parseField('yaw_deg');

  if (
    x_m === null ||
    y_m === null ||
    z_m === null ||
    roll_deg === null ||
    pitch_deg === null ||
    yaw_deg === null
  ) {
    return {valid: false, values: null, errors};
  }

  return {
    valid: true,
    values: {x_m, y_m, z_m, roll_deg, pitch_deg, yaw_deg},
    errors,
  };
}

interface TransformTabProps {
  camera: CameraState;
  disabled: boolean;
  unsavedChanges: boolean;
  saving: boolean;
  onSaveConfig: () => Promise<void>;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<boolean | void>;
}

export const TransformTab = memo(function TransformTab({
  camera,
  disabled,
  unsavedChanges,
  saving,
  onSaveConfig,
  onUpdateConfig,
}: TransformTabProps) {
  const xId = useId();
  const yId = useId();
  const zId = useId();
  const rollId = useId();
  const pitchId = useId();
  const yawId = useId();

  const synced = initMountInputs(camera.extrinsics, camera.raw_invalid_extrinsics);
  const isExtrinsicsNull = camera.extrinsics === null;

  const [xM, setXM] = useState(synced.x_m);
  const [yM, setYM] = useState(synced.y_m);
  const [zM, setZM] = useState(synced.z_m);
  const [rollDeg, setRollDeg] = useState(synced.roll_deg);
  const [pitchDeg, setPitchDeg] = useState(synced.pitch_deg);
  const [yawDeg, setYawDeg] = useState(synced.yaw_deg);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setXM(synced.x_m);
    setYM(synced.y_m);
    setZM(synced.z_m);
    setRollDeg(synced.roll_deg);
    setPitchDeg(synced.pitch_deg);
    setYawDeg(synced.yaw_deg);
  }, [
    camera.stable_key,
    isExtrinsicsNull,
    synced.x_m,
    synced.y_m,
    synced.z_m,
    synced.roll_deg,
    synced.pitch_deg,
    synced.yaw_deg,
  ]);

  const validation = validateMountInputs({
    x_m: xM,
    y_m: yM,
    z_m: zM,
    roll_deg: rollDeg,
    pitch_deg: pitchDeg,
    yaw_deg: yawDeg,
  });

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!validation.valid || !validation.values || disabled || busy) return;
    setBusy(true);
    try {
      await onUpdateConfig({
        extrinsics: validation.values,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="tabpanel-inner">
      <UnsavedChangesBanner
        unsaved={unsavedChanges}
        disabled={disabled}
        saving={saving}
        onSave={onSaveConfig}
        context="Save to Mac mini after tuning Robot-to-Camera mounts so transforms survive robot power cycles."
      />

      {isExtrinsicsNull && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <span className="alert-icon">
            <IconXOctagon size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              Invalid or missing camera mount extrinsics
            </span>
            <p className="alert-detail">
              {camera.extrinsics_error ? `${camera.extrinsics_error} ` : ''}
              All six mount values (X, Y, Z within ±{MAX_EXTRINSIC_TRANSLATION_M} m and Roll, Pitch, Yaw) must be entered and applied to clear the invalid mount state.
            </p>
          </div>
        </div>
      )}

      {/* Interactive 3D Robot-to-Camera Mount Preview (updates live as inputs change) */}
      <RobotMountPreview3D mount={validation.values} />
      <form onSubmit={(e) => void handleSubmit(e)} className="stack-sm">
        <fieldset className="fieldset-box">
          <legend>Camera Position on Robot (m)</legend>
          <div className="field-label-group">
            <span className="field-label-group-lead">
              <span className="field-hint">
                Carpet drivetrain center &rarr; lens center (±{MAX_EXTRINSIC_TRANSLATION_M} m)
              </span>
              <span
                className="label-help-tip"
                title={`Measure from the center of the robot drivetrain on the carpet to the camera lens center (within ±${MAX_EXTRINSIC_TRANSLATION_M} m, WPILib NWU).`}
                aria-label={`Measure from the center of the robot drivetrain on the carpet to the camera lens center (within ±${MAX_EXTRINSIC_TRANSLATION_M} m, WPILib NWU).`}
              >
                ?
              </span>
            </span>
          </div>

          <div className="grid-3">
            <div className="field-group">
              <label htmlFor={xId} className="field-label">
                X (m)
              </label>
              <input
                id={xId}
                type="number"
                step={MOUNT_LINEAR_STEP_M}
                className="field-input field-input-mono"
                value={xM}
                aria-invalid={Boolean(validation.errors.x_m)}
                disabled={disabled || busy}
                onChange={(e) => setXM(e.target.value)}
              />
              <span className="field-hint">+ Forward</span>
              {xM.trim() !== '' && validation.errors.x_m && (
                <span className="field-hint text-fault">{validation.errors.x_m}</span>
              )}
            </div>

            <div className="field-group">
              <label htmlFor={yId} className="field-label">
                Y (m)
              </label>
              <input
                id={yId}
                type="number"
                step={MOUNT_LINEAR_STEP_M}
                className="field-input field-input-mono"
                value={yM}
                aria-invalid={Boolean(validation.errors.y_m)}
                disabled={disabled || busy}
                onChange={(e) => setYM(e.target.value)}
              />
              <span className="field-hint">+ Left</span>
              {yM.trim() !== '' && validation.errors.y_m && (
                <span className="field-hint text-fault">{validation.errors.y_m}</span>
              )}
            </div>

            <div className="field-group">
              <label htmlFor={zId} className="field-label">
                Z (m)
              </label>
              <input
                id={zId}
                type="number"
                step={MOUNT_LINEAR_STEP_M}
                className="field-input field-input-mono"
                value={zM}
                aria-invalid={Boolean(validation.errors.z_m)}
                disabled={disabled || busy}
                onChange={(e) => setZM(e.target.value)}
              />
              <span className="field-hint">+ Up</span>
              {zM.trim() !== '' && validation.errors.z_m && (
                <span className="field-hint text-fault">{validation.errors.z_m}</span>
              )}
            </div>
          </div>
        </fieldset>

        <fieldset className="fieldset-box">
          <legend>Camera Orientation (deg)</legend>
          <div className="field-label-group">
            <span className="field-label-group-lead">
              <span className="field-hint">
                WPILib NWU · <strong>+Pitch tilts lens DOWN</strong>
              </span>
              <span
                className="label-help-tip"
                title="Right-hand WPILib NWU rotations. Positive Pitch tilts the lens DOWN (use negative Pitch if angled upward). Portrait (±90°) and inverted (180°) mounts auto-display upright without altering raw sensor pixels."
                aria-label="Right-hand WPILib NWU rotations. Positive Pitch tilts the lens DOWN. Portrait and inverted mounts auto-display upright."
              >
                ?
              </span>
            </span>
          </div>

          <div className="grid-3">
            <div className="field-group">
              <label htmlFor={rollId} className="field-label">
                Roll (deg)
              </label>
              <input
                id={rollId}
                type="number"
                step={MOUNT_ANGLE_STEP_DEG}
                className="field-input field-input-mono"
                value={rollDeg}
                aria-invalid={Boolean(validation.errors.roll_deg)}
                disabled={disabled || busy}
                onChange={(e) => setRollDeg(e.target.value)}
              />
              <span className="field-hint">+ CW fwd</span>
              {rollDeg.trim() !== '' && validation.errors.roll_deg && (
                <span className="field-hint text-fault">{validation.errors.roll_deg}</span>
              )}
            </div>

            <div className="field-group">
              <label htmlFor={pitchId} className="field-label">
                Pitch (deg)
              </label>
              <input
                id={pitchId}
                type="number"
                step={MOUNT_ANGLE_STEP_DEG}
                className="field-input field-input-mono"
                value={pitchDeg}
                aria-invalid={Boolean(validation.errors.pitch_deg)}
                disabled={disabled || busy}
                onChange={(e) => setPitchDeg(e.target.value)}
              />
              <span className="field-hint">+ Down</span>
              {pitchDeg.trim() !== '' && validation.errors.pitch_deg && (
                <span className="field-hint text-fault">{validation.errors.pitch_deg}</span>
              )}
            </div>

            <div className="field-group">
              <label htmlFor={yawId} className="field-label">
                Yaw (deg)
              </label>
              <input
                id={yawId}
                type="number"
                step={MOUNT_ANGLE_STEP_DEG}
                className="field-input field-input-mono"
                value={yawDeg}
                aria-invalid={Boolean(validation.errors.yaw_deg)}
                disabled={disabled || busy}
                onChange={(e) => setYawDeg(e.target.value)}
              />
              <span className="field-hint">+ Left CCW</span>
              {yawDeg.trim() !== '' && validation.errors.yaw_deg && (
                <span className="field-hint text-fault">{validation.errors.yaw_deg}</span>
              )}
            </div>
          </div>
        </fieldset>

        <div className="btn-row-split">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={disabled || busy || !validation.valid}
          >
            {busy ? 'Applying…' : 'Apply Transform'}
          </button>
          <button
            type="button"
            className="btn"
            disabled={disabled || busy}
            onClick={() => {
              const reset = initMountInputs(
                camera.extrinsics,
                camera.raw_invalid_extrinsics,
              );
              setXM(reset.x_m);
              setYM(reset.y_m);
              setZM(reset.z_m);
              setRollDeg(reset.roll_deg);
              setPitchDeg(reset.pitch_deg);
              setYawDeg(reset.yaw_deg);
            }}
          >
            Reset Inputs
          </button>
        </div>
      </form>
    </div>
  );
});
