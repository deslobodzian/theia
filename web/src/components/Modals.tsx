import {memo, useEffect, useId, useRef, useState} from 'react';
import type {CameraState, CopyFromCameraRequest} from '../types';
import {IconAlertTriangle, IconCopy, IconTrash, IconUpload} from './Icons';

interface CopySettingsDialogProps {
  open: boolean;
  targetCamera: CameraState;
  allCameras: CameraState[];
  disabled: boolean;
  onClose: () => void;
  onConfirm: (req: CopyFromCameraRequest) => Promise<boolean | void>;
}

export const CopySettingsDialog = memo(function CopySettingsDialog({
  open,
  targetCamera,
  allCameras,
  disabled,
  onClose,
  onConfirm,
}: CopySettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const sourceSelectId = useId();
  const calWarnId = useId();

  const otherCameras = allCameras.filter(
    (c) => c.stable_key !== targetCamera.stable_key,
  );
  const [sourceKey, setSourceKey] = useState(otherCameras[0]?.stable_key ?? '');
  const [copyDetector, setCopyDetector] = useState(true);
  const [copyStream, setCopyStream] = useState(true);
  const [copyControls, setCopyControls] = useState(true);
  const [copyCalibration, setCopyCalibration] = useState(false);
  const [confirmCalWarn, setConfirmCalWarn] = useState(false);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setSourceKey(otherCameras[0]?.stable_key ?? '');
      setCopyCalibration(false);
      setConfirmCalWarn(false);
      setActionError(null);
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open, otherCameras.length]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    const handleClose = () => {
      dlg.returnValue = '';
      onClose();
    };
    dlg.addEventListener('close', handleClose);
    return () => dlg.removeEventListener('close', handleClose);
  }, [onClose]);

  const canSubmit =
    !disabled &&
    !busy &&
    Boolean(sourceKey) &&
    (copyDetector || copyStream || copyControls || copyCalibration) &&
    (!copyCalibration || confirmCalWarn);

  async function handleApply() {
    if (!canSubmit) return;
    setBusy(true);
    setActionError(null);
    try {
      const result = await onConfirm({
        source_key: sourceKey,
        copy_detector: copyDetector,
        copy_stream: copyStream,
        copy_controls: copyControls,
        copy_calibration: copyCalibration,
        confirm_calibration_warning: confirmCalWarn,
      });
      if (result === false) {
        setActionError('Failed to copy camera settings. Check server connection and try again.');
        return;
      }
      dialogRef.current?.close();
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : 'Failed to copy camera settings.',
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog"
      aria-labelledby={titleId}
    >
      <div className="modal-header">
        <h2 id={titleId} className="row-wrap">
          <IconCopy size={18} />
          <span>Copy Settings to {targetCamera.name}</span>
        </h2>
      </div>

      <div className="modal-body">
        {otherCameras.length === 0 ? (
          <p className="field-hint">
            No other cameras are configured on this Mac mini to copy settings from.
          </p>
        ) : (
          <>
            <div className="field-group">
              <label htmlFor={sourceSelectId} className="field-label">
                Copy from source camera
              </label>
              <span className="field-hint">
                Select another camera whose tuning parameters you want to replicate.
              </span>
              <select
                id={sourceSelectId}
                className="field-select"
                value={sourceKey}
                onChange={(e) => setSourceKey(e.target.value)}
                disabled={disabled || busy}
              >
                {otherCameras.map((c) => (
                  <option key={c.stable_key} value={c.stable_key}>
                    {c.name} ({c.usb_port || c.stable_key})
                  </option>
                ))}
              </select>
            </div>

            <fieldset className="fieldset-box">
              <legend>Settings to copy</legend>
              <label className="check-label" htmlFor="copy-det">
                <input
                  id="copy-det"
                  type="checkbox"
                  checked={copyDetector}
                  onChange={(e) => setCopyDetector(e.target.checked)}
                />
                <span>Detector settings (backend, family, decimation, margin)</span>
              </label>
              <label className="check-label" htmlFor="copy-stream">
                <input
                  id="copy-stream"
                  type="checkbox"
                  checked={copyStream}
                  onChange={(e) => setCopyStream(e.target.checked)}
                />
                <span>Stream bandwidth settings (scale, max FPS, quality)</span>
              </label>
              <label className="check-label" htmlFor="copy-controls">
                <input
                  id="copy-controls"
                  type="checkbox"
                  checked={copyControls}
                  onChange={(e) => setCopyControls(e.target.checked)}
                />
                <span>Exposure &amp; gain targets</span>
              </label>
              <label className="check-label" htmlFor="copy-cal">
                <input
                  id="copy-cal"
                  type="checkbox"
                  checked={copyCalibration}
                  onChange={(e) => {
                    setCopyCalibration(e.target.checked);
                    if (!e.target.checked) setConfirmCalWarn(false);
                  }}
                />
                <span>Lens calibration intrinsics (NOT recommended across units)</span>
              </label>
            </fieldset>

            {copyCalibration && (
              <div className="alert-banner alert-banner-warn" id={calWarnId}>
                <span className="alert-icon">
                  <IconAlertTriangle size={18} />
                </span>
                <div className="alert-body stack-sm">
                  <span className="alert-title">
                    Calibration Warning: Different Physical Lenses Have Different Intrinsics
                  </span>
                  <p className="alert-detail">
                    Even identical camera models vary in focal length and optical center due to lens mounting tolerances. Copying calibration across two different physical units causes systematic range and robot pose errors. Run Guided Calibration on each camera whenever possible.
                  </p>
                  <label className="check-label" htmlFor="confirm-cal-risk">
                    <input
                      id="confirm-cal-risk"
                      type="checkbox"
                      checked={confirmCalWarn}
                      aria-describedby={calWarnId}
                      onChange={(e) => setConfirmCalWarn(e.target.checked)}
                    />
                    <span>
                      <strong>I understand the pose accuracy risk</strong> and want to copy calibration anyway.
                    </span>
                  </label>
                </div>
              </div>
            )}
            {actionError && (
              <div className="alert-banner alert-banner-fault" role="alert">
                <span className="alert-icon">
                  <IconAlertTriangle size={18} />
                </span>
                <div className="alert-body">
                  <span className="alert-title">Cannot copy settings</span>
                  <p className="alert-detail">{actionError}</p>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      <div className="modal-footer">
        <button
          type="button"
          className="btn"
          autoFocus
          onClick={() => dialogRef.current?.close()}
        >
          Cancel
        </button>
        <button
          type="button"
          className={copyCalibration ? 'btn btn-danger' : 'btn btn-primary'}
          disabled={!canSubmit}
          onClick={() => void handleApply()}
        >
          {busy ? 'Copying…' : 'Copy Selected Settings'}
        </button>
      </div>
    </dialog>
  );
});

interface ImportConfigDialogProps {
  open: boolean;
  disabled: boolean;
  onClose: () => void;
  onImport: (configObj: unknown) => Promise<void>;
}

export const ImportConfigDialog = memo(function ImportConfigDialog({
  open,
  disabled,
  onClose,
  onImport,
}: ImportConfigDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const fileInputId = useId();
  const textAreaId = useId();

  const [jsonText, setJsonText] = useState('');
  const [selectedFileName, setSelectedFileName] = useState('');
  const [parseError, setParseError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setParseError(null);
      setSelectedFileName('');
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    const handleClose = () => {
      dlg.returnValue = '';
      onClose();
    };
    dlg.addEventListener('close', handleClose);
    return () => dlg.removeEventListener('close', handleClose);
  }, [onClose]);

  async function handleFileChange(file: File | null) {
    if (!file) return;
    setSelectedFileName(file.name);
    try {
      const text = await file.text();
      setJsonText(text);
      JSON.parse(text);
      setParseError(null);
    } catch (err) {
      setParseError(`Invalid JSON file: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function handleImport() {
    setParseError(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(jsonText);
    } catch (err) {
      setParseError(`JSON syntax error: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }
    setBusy(true);
    try {
      await onImport(parsed);
      setJsonText('');
      dialogRef.current?.close();
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog"
      aria-labelledby={titleId}
    >
      <div className="modal-header">
        <h2 id={titleId} className="row-wrap">
          <IconUpload size={18} />
          <span>Import Vision Configuration JSON</span>
        </h2>
      </div>

      <div className="modal-body">
        <p className="field-hint">
          Upload a previously exported Mac mini vision config file or paste JSON below. Existing camera transforms, calibrations, and NetworkTables settings will be replaced.
        </p>

        <div className="field-group">
          <span className="field-label">Choose config .json file</span>
          <div className="file-picker-row">
            <label className="file-picker-btn" htmlFor={fileInputId}>
              <IconUpload size={14} />
              <span>Choose JSON…</span>
              <input
                id={fileInputId}
                type="file"
                accept=".json,application/json"
                disabled={disabled || busy}
                onChange={(e) => void handleFileChange(e.target.files?.[0] ?? null)}
              />
            </label>
            <span className="file-picker-name">
              {selectedFileName || 'No file selected'}
            </span>
          </div>
        </div>

        <div className="field-group">
          <label htmlFor={textAreaId} className="field-label">
            Configuration JSON
          </label>
          <textarea
            id={textAreaId}
            rows={8}
            className="field-textarea field-input-mono"
            value={jsonText}
            onChange={(e) => {
              setJsonText(e.target.value);
              setParseError(null);
            }}
            disabled={disabled || busy}
            spellCheck={false}
          />
        </div>

        {parseError && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">Cannot import configuration</span>
              <p className="alert-detail">{parseError}</p>
            </div>
          </div>
        )}
      </div>

      <div className="modal-footer">
        <button
          type="button"
          className="btn"
          autoFocus
          onClick={() => dialogRef.current?.close()}
        >
          Cancel
        </button>
        <button
          type="button"
          className="btn btn-primary"
          disabled={disabled || busy || jsonText.trim().length === 0}
          onClick={() => void handleImport()}
        >
          {busy ? 'Importing…' : 'Import Configuration'}
        </button>
      </div>
    </dialog>
  );
});

interface DeleteCameraDialogProps {
  camera: CameraState | null;
  disabled: boolean;
  onClose: () => void;
  onConfirm: (stableKey: string) => Promise<boolean | void>;
}

export const DeleteCameraDialog = memo(function DeleteCameraDialog({
  camera,
  disabled,
  onClose,
  onConfirm,
}: DeleteCameraDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (camera && !dlg.open) {
      setActionError(null);
      dlg.showModal();
    } else if (!camera && dlg.open) {
      dlg.close();
    }
  }, [camera]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    const handleClose = () => {
      dlg.returnValue = '';
      onClose();
    };
    dlg.addEventListener('close', handleClose);
    return () => dlg.removeEventListener('close', handleClose);
  }, [onClose]);

  async function handleDelete() {
    if (!camera || disabled || busy) return;
    setBusy(true);
    setActionError(null);
    try {
      const result = await onConfirm(camera.stable_key);
      if (result === false) {
        setActionError('Failed to remove saved camera. Check server connection and try again.');
        return;
      }
      dialogRef.current?.close();
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : 'Failed to remove saved camera.',
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog"
      aria-labelledby={titleId}
    >
      <div className="modal-header">
        <h2 id={titleId} className="row-wrap">
          <IconTrash size={18} />
          <span>Remove Saved Offline Camera?</span>
        </h2>
      </div>

      <div className="modal-body">
        {camera && (
          <div className="alert-banner alert-banner-warn">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">
                Permanently remove &ldquo;{camera.name}&rdquo; ({camera.stable_key})?
              </span>
              <p className="alert-detail">
                This deletes its saved Robot-to-Camera extrinsics, detector settings, and per-resolution lens calibrations from configuration memory. If the camera is merely unplugged right now, click Cancel and plug it back in instead.
              </p>
            </div>
          </div>
        )}
        {actionError && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">Cannot remove camera</span>
              <p className="alert-detail">{actionError}</p>
            </div>
          </div>
        )}
      </div>

      <div className="modal-footer">
        <button
          type="button"
          className="btn"
          autoFocus
          onClick={() => dialogRef.current?.close()}
        >
          Cancel
        </button>
        <button
          type="button"
          className="btn btn-danger"
          disabled={disabled || busy || !camera}
          onClick={() => void handleDelete()}
        >
          {busy ? 'Removing…' : 'Remove Saved Camera'}
        </button>
      </div>
    </dialog>
  );
});
