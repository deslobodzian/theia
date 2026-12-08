import {useEffect, useId, useState, type FormEvent} from 'react';
import type {CameraConfigPatch, CameraState} from '../types';
import {UnsavedChangesBanner} from './CameraFaultBanners';
import {WpiAxisDiagram} from './Icons';

interface TransformTabProps {
  camera: CameraState;
  disabled: boolean;
  unsavedChanges: boolean;
  saving: boolean;
  onSaveConfig: () => Promise<void>;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<void>;
}

export function TransformTab({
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

  const [xM, setXM] = useState(camera.extrinsics.x_m.toFixed(3));
  const [yM, setYM] = useState(camera.extrinsics.y_m.toFixed(3));
  const [zM, setZM] = useState(camera.extrinsics.z_m.toFixed(3));
  const [rollDeg, setRollDeg] = useState(camera.extrinsics.roll_deg.toFixed(1));
  const [pitchDeg, setPitchDeg] = useState(camera.extrinsics.pitch_deg.toFixed(1));
  const [yawDeg, setYawDeg] = useState(camera.extrinsics.yaw_deg.toFixed(1));
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setXM(camera.extrinsics.x_m.toFixed(3));
    setYM(camera.extrinsics.y_m.toFixed(3));
    setZM(camera.extrinsics.z_m.toFixed(3));
    setRollDeg(camera.extrinsics.roll_deg.toFixed(1));
    setPitchDeg(camera.extrinsics.pitch_deg.toFixed(1));
    setYawDeg(camera.extrinsics.yaw_deg.toFixed(1));
  }, [
    camera.stable_key,
    camera.extrinsics.x_m,
    camera.extrinsics.y_m,
    camera.extrinsics.z_m,
    camera.extrinsics.roll_deg,
    camera.extrinsics.pitch_deg,
    camera.extrinsics.yaw_deg,
  ]);

  const parsed = {
    x: Number(xM),
    y: Number(yM),
    z: Number(zM),
    roll: Number(rollDeg),
    pitch: Number(pitchDeg),
    yaw: Number(yawDeg),
  };
  const valid = Object.values(parsed).every((n) => Number.isFinite(n));

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!valid || disabled || busy) return;
    setBusy(true);
    try {
      await onUpdateConfig({
        extrinsics: {
          x_m: parsed.x,
          y_m: parsed.y,
          z_m: parsed.z,
          roll_deg: parsed.roll,
          pitch_deg: parsed.pitch,
          yaw_deg: parsed.yaw,
        },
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

      {/* Inline SVG WPILib NWU Axis Diagram right beside the transform inputs */}
      <WpiAxisDiagram />

      <form onSubmit={(e) => void handleSubmit(e)} className="stack-md">
        <fieldset className="fieldset-box">
          <legend>Camera Position on Robot (meters)</legend>
          <span className="field-hint">
            Measure from the center of the robot drivetrain on the carpet to the camera lens center.
          </span>

          <div className="grid-3">
            <div className="field-group">
              <label htmlFor={xId} className="field-label">
                X (m)
              </label>
              <span className="field-hint">+ Forward</span>
              <input
                id={xId}
                type="number"
                step="0.005"
                className="field-input field-input-mono"
                value={xM}
                disabled={disabled || busy}
                onChange={(e) => setXM(e.target.value)}
              />
            </div>

            <div className="field-group">
              <label htmlFor={yId} className="field-label">
                Y (m)
              </label>
              <span className="field-hint">+ Left</span>
              <input
                id={yId}
                type="number"
                step="0.005"
                className="field-input field-input-mono"
                value={yM}
                disabled={disabled || busy}
                onChange={(e) => setYM(e.target.value)}
              />
            </div>

            <div className="field-group">
              <label htmlFor={zId} className="field-label">
                Z (m)
              </label>
              <span className="field-hint">+ Up</span>
              <input
                id={zId}
                type="number"
                step="0.005"
                className="field-input field-input-mono"
                value={zM}
                disabled={disabled || busy}
                onChange={(e) => setZM(e.target.value)}
              />
            </div>
          </div>
        </fieldset>

        <fieldset className="fieldset-box">
          <legend>Camera Orientation (degrees)</legend>
          <span className="field-hint">
            Right-hand WPILib NWU rotations. Remember: <strong>positive Pitch tilts the lens DOWN</strong> (use negative Pitch if angled upward at high tags). Portrait (±90°) and inverted (180°) mounts automatically display the camera view upright (0° / 90° / 180° / 270°) without altering raw sensor pixels.
          </span>

          <div className="grid-3">
            <div className="field-group">
              <label htmlFor={rollId} className="field-label">
                Roll (deg)
              </label>
              <span className="field-hint">+ CW fwd</span>
              <input
                id={rollId}
                type="number"
                step="0.5"
                className="field-input field-input-mono"
                value={rollDeg}
                disabled={disabled || busy}
                onChange={(e) => setRollDeg(e.target.value)}
              />
            </div>

            <div className="field-group">
              <label htmlFor={pitchId} className="field-label">
                Pitch (deg)
              </label>
              <span className="field-hint">+ Down</span>
              <input
                id={pitchId}
                type="number"
                step="0.5"
                className="field-input field-input-mono"
                value={pitchDeg}
                disabled={disabled || busy}
                onChange={(e) => setPitchDeg(e.target.value)}
              />
            </div>

            <div className="field-group">
              <label htmlFor={yawId} className="field-label">
                Yaw (deg)
              </label>
              <span className="field-hint">+ Left CCW</span>
              <input
                id={yawId}
                type="number"
                step="0.5"
                className="field-input field-input-mono"
                value={yawDeg}
                disabled={disabled || busy}
                onChange={(e) => setYawDeg(e.target.value)}
              />
            </div>
          </div>
        </fieldset>

        <div className="row-wrap">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={disabled || busy || !valid}
          >
            {busy ? 'Applying…' : 'Apply Robot -> Camera Transform'}
          </button>
          <button
            type="button"
            className="btn"
            disabled={disabled || busy}
            onClick={() => {
              setXM(camera.extrinsics.x_m.toFixed(3));
              setYM(camera.extrinsics.y_m.toFixed(3));
              setZM(camera.extrinsics.z_m.toFixed(3));
              setRollDeg(camera.extrinsics.roll_deg.toFixed(1));
              setPitchDeg(camera.extrinsics.pitch_deg.toFixed(1));
              setYawDeg(camera.extrinsics.yaw_deg.toFixed(1));
            }}
          >
            Reset Inputs
          </button>
        </div>
      </form>
    </div>
  );
}
