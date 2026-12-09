import {useEffect, useId, useMemo, useRef, useState, type FormEvent} from 'react';
import {
  BANDWIDTH_FAULT_RATIO,
  BANDWIDTH_WARN_RATIO,
  MAX_LATENCY_OFFSET_MS,
  MIN_LATENCY_OFFSET_MS,
  resolveCapabilityBounds,
  type CameraConfigPatch,
  type CameraMode,
  type CameraState,
} from '../types';
import {StatusBadge} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconCamera,
  IconCameraOff,
  IconCopy,
  IconCrosshair,
  IconPause,
  IconPlay,
} from './Icons';

interface CaptureStreamTabProps {
  camera: CameraState;
  totalBandwidthKbps: number;
  bandwidthCapKbps: number;
  disabled: boolean;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<void>;
  onIdentify: () => Promise<void>;
  onOpenCopyDialog: () => void;
}

// Frame rate below 80% of requested is flagged degraded in the readback table.
const FPS_DEGRADED_RATIO = 0.8;

// Dashboard JPEG stream tuning slider ranges (within server/vision_server.cc caps).
const MIN_STREAM_FPS = 5;
const MAX_STREAM_FPS = 60;
const STREAM_FPS_STEP = 5;
const MIN_JPEG_QUALITY = 30;
const MAX_JPEG_QUALITY = 95;
const JPEG_QUALITY_STEP = 5;

const FALLBACK_MODE_PRESETS: CameraMode[] = [
  {width: 1280, height: 800, fps: 120, format: 'Gray8'},
  {width: 1280, height: 800, fps: 60, format: 'Gray8'},
  {width: 1280, height: 720, fps: 60, format: 'Gray8'},
  {width: 1280, height: 720, fps: 30, format: 'Gray8'},
  {width: 640, height: 480, fps: 90, format: 'Gray8'},
  {width: 1920, height: 1080, fps: 30, format: 'Yuyv'},
];

function modeOptionKey(m: CameraMode): string {
  return `${m.width}x${m.height}@${Math.round(m.fps)}:${m.format || 'Gray8'}`;
}

function formatModeLabel(m: CameraMode): string {
  return `${m.width} × ${m.height} @ ${Math.round(m.fps)} fps (${m.format || 'Gray8'})`;
}

export function CaptureStreamTab({
  camera,
  totalBandwidthKbps,
  bandwidthCapKbps,
  disabled,
  onUpdateConfig,
  onIdentify,
  onOpenCopyDialog,
}: CaptureStreamTabProps) {
  const nameId = useId();
  const modeId = useId();
  const autoExpId = useId();
  const expId = useId();
  const autoGainId = useId();
  const gainId = useId();
  const scaleId = useId();
  const maxFpsId = useId();
  const qualityId = useId();
  const streamEnabledId = useId();
  const latencyOffsetId = useId();
  const latencyOffsetHintId = useId();
  const latencyOffsetErrId = useId();

  const {
    minExposureMs: minExpMs,
    maxExposureMs: maxExpMs,
    exposureStepMs: expStep,
    minGain,
    maxGain,
    gainStep,
    clampExposureMs: clampExp,
    clampGain,
  } = resolveCapabilityBounds(camera.capabilities);

  const [nameInput, setNameInput] = useState(camera.name);
  const [expDraft, setExpDraft] = useState(() =>
    clampExp(camera.requested_controls.exposure_ms),
  );
  const [gainDraft, setGainDraft] = useState(() =>
    clampGain(camera.requested_controls.gain),
  );
  const [maxFpsDraft, setMaxFpsDraft] = useState(camera.stream.max_fps);
  const [qualityDraft, setQualityDraft] = useState(camera.stream.quality);
  const currentLatencyOffsetMs =
    typeof camera.latency_offset_ms === 'number' &&
    Number.isFinite(camera.latency_offset_ms)
      ? camera.latency_offset_ms
      : 0;
  const [latencyOffsetDraft, setLatencyOffsetDraft] = useState(() =>
    String(currentLatencyOffsetMs),
  );
  const [latencyOffsetError, setLatencyOffsetError] = useState<string | null>(
    null,
  );
  const draggingFieldRef = useRef<'exp' | 'gain' | 'fps' | 'quality' | null>(null);
  const [busy, setBusy] = useState(false);

  const availableModes = useMemo(() => {
    const raw =
      camera.supported_modes && camera.supported_modes.length > 0
        ? camera.supported_modes
        : FALLBACK_MODE_PRESETS;
    const seen = new Set<string>();
    const out: CameraMode[] = [];
    for (const m of raw) {
      const k = modeOptionKey(m);
      if (!seen.has(k)) {
        seen.add(k);
        out.push(m);
      }
    }
    return out;
  }, [camera.supported_modes]);

  const usingHardwareModes = Boolean(
    camera.supported_modes && camera.supported_modes.length > 0,
  );
  const streamEnabled = camera.stream.enabled !== false;

  useEffect(() => {
    setNameInput(camera.name);
  }, [camera.stable_key, camera.name]);

  useEffect(() => {
    if (draggingFieldRef.current !== 'exp') {
      setExpDraft(clampExp(camera.requested_controls.exposure_ms));
    }
  }, [camera.stable_key, camera.requested_controls.exposure_ms, minExpMs, maxExpMs]);

  useEffect(() => {
    if (draggingFieldRef.current !== 'gain') {
      setGainDraft(clampGain(camera.requested_controls.gain));
    }
  }, [camera.stable_key, camera.requested_controls.gain, minGain, maxGain]);

  useEffect(() => {
    if (draggingFieldRef.current !== 'fps') {
      setMaxFpsDraft(camera.stream.max_fps);
    }
  }, [camera.stable_key, camera.stream.max_fps]);

  useEffect(() => {
    if (draggingFieldRef.current !== 'quality') {
      setQualityDraft(camera.stream.quality);
    }
  }, [camera.stable_key, camera.stream.quality]);

  useEffect(() => {
    setLatencyOffsetDraft(String(currentLatencyOffsetMs));
    setLatencyOffsetError(null);
  }, [camera.stable_key, currentLatencyOffsetMs]);

  async function runPatch(patch: CameraConfigPatch) {
    setBusy(true);
    try {
      await onUpdateConfig(patch);
    } finally {
      setBusy(false);
    }
  }

  function handleRenameSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = nameInput.trim();
    if (!trimmed || trimmed === camera.name) return;
    void runPatch({name: trimmed});
  }

  function handleLatencyOffsetSubmit(e: FormEvent) {
    e.preventDefault();
    if (disabled || busy) return;
    const raw = latencyOffsetDraft.trim();
    const parsed = raw === '' ? Number.NaN : Number(raw);
    if (
      !Number.isFinite(parsed) ||
      parsed < MIN_LATENCY_OFFSET_MS ||
      parsed > MAX_LATENCY_OFFSET_MS
    ) {
      setLatencyOffsetError(
        `Latency offset must be a finite number between ${MIN_LATENCY_OFFSET_MS} and ${MAX_LATENCY_OFFSET_MS} ms.`,
      );
      return;
    }
    setLatencyOffsetError(null);
    void runPatch({latency_offset_ms: parsed});
  }

  const currentModeKey = modeOptionKey(camera.requested_mode);
  const hasCurrentInModes = availableModes.some(
    (m) => modeOptionKey(m) === currentModeKey,
  );
  const resMismatch =
    camera.negotiated_mode.width > 0 &&
    (camera.negotiated_mode.width !== camera.requested_mode.width ||
      camera.negotiated_mode.height !== camera.requested_mode.height);
  const fpsMismatch =
    camera.fps_degraded ||
    (camera.requested_mode.fps > 0 &&
      camera.actual_fps > 0 &&
      camera.actual_fps < camera.requested_mode.fps * FPS_DEGRADED_RATIO);
  const fmtMismatch =
    Boolean(camera.negotiated_mode.format) &&
    Boolean(camera.requested_mode.format) &&
    camera.negotiated_mode.format !== camera.requested_mode.format;

  return (
    <div className="tabpanel-inner">
      {/* Identity, Enable/Disable, Identify & Copy */}
      <fieldset className="fieldset-box">
        <legend>Camera Identity &amp; Power</legend>

        <form onSubmit={handleRenameSubmit} className="field-group">
          <label htmlFor={nameId} className="field-label">
            Camera Name
          </label>
          <span className="field-hint">
            Friendly position name (e.g. front-left). Hardware binding stays locked to stable key{' '}
            <code>{camera.stable_key}</code>
            {camera.usb_port && camera.usb_port !== camera.stable_key
              ? ` (${camera.usb_port})`
              : ''}
            .
          </span>
          <div className="row-wrap">
            <input
              id={nameId}
              type="text"
              className="field-input"
              style={{flex: '1 1 160px'}}
              value={nameInput}
              disabled={disabled || busy}
              onChange={(e) => setNameInput(e.target.value)}
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={disabled || busy || nameInput.trim() === '' || nameInput.trim() === camera.name}
            >
              Rename
            </button>
          </div>
        </form>

        <div className="row-wrap">
          <button
            type="button"
            className="btn"
            disabled={disabled || busy}
            aria-pressed={camera.enabled}
            onClick={() => void runPatch({enabled: !camera.enabled})}
          >
            {camera.enabled ? <IconCamera size={16} /> : <IconCameraOff size={16} />}
            <span>{camera.enabled ? 'Enabled (Click to Disable)' : 'Disabled (Click to Enable)'}</span>
          </button>

          <button
            type="button"
            className="btn"
            onClick={() => void onIdentify()}
          >
            <IconCrosshair size={16} />
            <span>
              {camera.identify_active ? 'Identifying (5s)…' : 'Identify Camera'}
            </span>
          </button>

          <button
            type="button"
            className="btn"
            disabled={disabled}
            onClick={onOpenCopyDialog}
          >
            <IconCopy size={16} />
            <span>Copy Settings From…</span>
          </button>
        </div>
      </fieldset>

      {/* Requested vs Negotiated Capture Mode */}
      <fieldset className="fieldset-box">
        <legend>Capture Mode Readback (Requested vs Negotiated)</legend>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={modeId}>Requested Capture Mode</label>
            <span className="badge badge-neutral">
              {usingHardwareModes
                ? `${availableModes.length} hardware modes`
                : 'Generic presets'}
            </span>
          </div>
          <span className="field-hint">
            {usingHardwareModes
              ? 'Queried directly from camera hardware (AVFoundation/V4L2). Changing resolution requires calibration for that WxH size.'
              : 'Changing resolution requires a calibration for that exact WxH size before 3D pose is trusted.'}
          </span>
          <select
            id={modeId}
            className="field-select mono"
            disabled={disabled || busy}
            value={hasCurrentInModes ? currentModeKey : 'custom'}
            onChange={(e) => {
              const chosen = availableModes.find(
                (m) => modeOptionKey(m) === e.target.value,
              );
              if (chosen) {
                void runPatch({
                  requested_mode: {
                    width: chosen.width,
                    height: chosen.height,
                    fps: chosen.fps,
                    format: chosen.format,
                  },
                });
              }
            }}
          >
            {!hasCurrentInModes && (
              <option value="custom">
                Current: {formatModeLabel(camera.requested_mode)}
              </option>
            )}
            {availableModes.map((m) => {
              const key = modeOptionKey(m);
              return (
                <option key={key} value={key}>
                  {formatModeLabel(m)}
                </option>
              );
            })}
          </select>
        </div>

        <table className="readback-table">
          <thead>
            <tr>
              <th scope="col">Parameter</th>
              <th scope="col">Requested</th>
              <th scope="col">Negotiated / Actual</th>
            </tr>
          </thead>
          <tbody>
            <tr className={resMismatch ? 'readback-mismatch' : undefined}>
              <td>Resolution</td>
              <td className="mono">
                {camera.requested_mode.width} x {camera.requested_mode.height}
              </td>
              <td className="mono">
                {camera.negotiated_mode.width} x {camera.negotiated_mode.height}
                {resMismatch ? ' (MISMATCH)' : ''}
              </td>
            </tr>
            <tr className={fpsMismatch ? 'readback-mismatch' : undefined}>
              <td>Frame Rate</td>
              <td className="mono">{camera.requested_mode.fps} fps</td>
              <td className="mono">
                {camera.actual_fps.toFixed(1)} fps (neg. {camera.negotiated_mode.fps} fps)
                {fpsMismatch ? ' (DEGRADED)' : ''}
              </td>
            </tr>
            <tr className={fmtMismatch ? 'readback-mismatch' : undefined}>
              <td>Pixel Format</td>
              <td className="mono">{camera.requested_mode.format || '—'}</td>
              <td className="mono">{camera.negotiated_mode.format || '—'}</td>
            </tr>
          </tbody>
        </table>
      </fieldset>

      {/* Timestamp Latency Calibration */}
      <fieldset className="fieldset-box">
        <legend>Timestamp Latency Offset</legend>

        <form onSubmit={handleLatencyOffsetSubmit} noValidate className="field-group">
          <div className="field-label">
            <label htmlFor={latencyOffsetId}>Manual Latency Offset (ms)</label>
            <span className="badge badge-neutral mono">
              {currentLatencyOffsetMs.toFixed(1)} ms
            </span>
          </div>
          <span id={latencyOffsetHintId} className="field-hint">
            Range {MIN_LATENCY_OFFSET_MS} to +{MAX_LATENCY_OFFSET_MS} ms. Positive values subtract extra USB/ISP transport delay so published pose timestamps match true exposure midpoint.
          </span>
          <div className="row-wrap">
            <input
              id={latencyOffsetId}
              name="latency_offset_ms"
              type="number"
              step="any"
              min={MIN_LATENCY_OFFSET_MS}
              max={MAX_LATENCY_OFFSET_MS}
              className="field-input field-input-mono"
              style={{flex: '1 1 140px'}}
              value={latencyOffsetDraft}
              aria-describedby={
                latencyOffsetError
                  ? `${latencyOffsetHintId} ${latencyOffsetErrId}`
                  : latencyOffsetHintId
              }
              aria-invalid={latencyOffsetError ? 'true' : undefined}
              disabled={disabled || busy}
              onChange={(e) => {
                setLatencyOffsetDraft(e.target.value);
                if (latencyOffsetError) setLatencyOffsetError(null);
              }}
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={disabled || busy}
            >
              Apply Offset
            </button>
          </div>
          {latencyOffsetError && (
            <p
              id={latencyOffsetErrId}
              className="field-hint text-fault"
              role="alert"
            >
              {latencyOffsetError}
            </p>
          )}
        </form>
      </fieldset>

      {/* Exposure & Gain (Honest AVFoundation capability check — NEVER show a dead slider!) */}
      <fieldset className="fieldset-box">
        <legend>Exposure &amp; Gain Controls</legend>

        {!camera.capabilities.manual_exposure_supported ? (
          <div className="alert-banner alert-banner-warn">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">
                Manual Exposure Not Supported by AVFoundation
              </span>
              <p className="alert-detail">
                {camera.capabilities.notice ||
                  'macOS AVFoundation does not expose manual exposure duration for this USB camera. The driver is running hardware auto-exposure; no dead slider is shown.'}
              </p>
            </div>
          </div>
        ) : (
          <div className="stack-sm">
            <label className="check-label" htmlFor={autoExpId}>
              <input
                id={autoExpId}
                type="checkbox"
                checked={camera.requested_controls.auto_exposure}
                disabled={disabled || busy}
                onChange={(e) =>
                  void runPatch({
                    controls: {auto_exposure: e.target.checked},
                  })
                }
              />
              <span>Auto Exposure (uncheck to lock fast shutter for crisp tags)</span>
            </label>

            {!camera.requested_controls.auto_exposure && (
              <div className="field-group">
                <div className="field-label">
                  <label htmlFor={expId}>Manual Exposure Duration</label>
                  <output htmlFor={expId} className="mono">
                    {expDraft.toFixed(1)} ms
                  </output>
                </div>
                <span className="field-hint">
                  Device range: {minExpMs.toFixed(1)}–{maxExpMs.toFixed(1)} ms. Lower exposure (2–6 ms) eliminates motion blur on moving robots; higher brightens dark gyms.
                </span>
                <input
                  id={expId}
                  type="range"
                  className="field-range"
                  min={minExpMs}
                  max={maxExpMs}
                  step={expStep}
                  value={clampExp(expDraft)}
                  disabled={disabled}
                  onPointerDown={() => {
                    draggingFieldRef.current = 'exp';
                  }}
                  onChange={(e) => setExpDraft(clampExp(Number(e.target.value)))}
                  onPointerUp={() => {
                    draggingFieldRef.current = null;
                    const val = clampExp(expDraft);
                    if (val !== camera.requested_controls.exposure_ms) {
                      void runPatch({
                        controls: {auto_exposure: false, exposure_ms: val},
                      });
                    }
                  }}
                  onKeyUp={() => {
                    const val = clampExp(expDraft);
                    if (val !== camera.requested_controls.exposure_ms) {
                      void runPatch({
                        controls: {auto_exposure: false, exposure_ms: val},
                      });
                    }
                  }}
                  onBlur={() => {
                    if (draggingFieldRef.current === 'exp') {
                      draggingFieldRef.current = null;
                      const val = clampExp(expDraft);
                      if (val !== camera.requested_controls.exposure_ms) {
                        void runPatch({
                          controls: {auto_exposure: false, exposure_ms: val},
                        });
                      }
                    }
                  }}
                />
              </div>
            )}
          </div>
        )}

        {!camera.capabilities.manual_gain_supported ? (
          <p className="field-hint">
            Manual sensor gain is controlled automatically by the camera driver on this device.
          </p>
        ) : (
          <div className="stack-sm">
            <label className="check-label" htmlFor={autoGainId}>
              <input
                id={autoGainId}
                type="checkbox"
                checked={camera.requested_controls.auto_gain}
                disabled={disabled || busy}
                onChange={(e) =>
                  void runPatch({
                    controls: {auto_gain: e.target.checked},
                  })
                }
              />
              <span>Auto Sensor Gain</span>
            </label>
            {!camera.requested_controls.auto_gain && (
              <div className="field-group">
                <div className="field-label">
                  <label htmlFor={gainId}>Manual Sensor Gain</label>
                  <output htmlFor={gainId} className="mono">
                    {gainStep < 1 ? gainDraft.toFixed(1) : Math.round(gainDraft)}
                  </output>
                </div>
                <span className="field-hint">
                  Device range: {minGain}–{maxGain} (raw sensor units). Boosts brightness when exposure is short; too high adds pixel noise.
                </span>
                <input
                  id={gainId}
                  type="range"
                  className="field-range"
                  min={minGain}
                  max={maxGain}
                  step={gainStep}
                  value={clampGain(gainDraft)}
                  disabled={disabled}
                  onPointerDown={() => {
                    draggingFieldRef.current = 'gain';
                  }}
                  onChange={(e) => setGainDraft(clampGain(Number(e.target.value)))}
                  onPointerUp={() => {
                    draggingFieldRef.current = null;
                    const val = clampGain(gainDraft);
                    if (val !== camera.requested_controls.gain) {
                      void runPatch({controls: {auto_gain: false, gain: val}});
                    }
                  }}
                  onKeyUp={() => {
                    const val = clampGain(gainDraft);
                    if (val !== camera.requested_controls.gain) {
                      void runPatch({controls: {auto_gain: false, gain: val}});
                    }
                  }}
                  onBlur={() => {
                    if (draggingFieldRef.current === 'gain') {
                      draggingFieldRef.current = null;
                      const val = clampGain(gainDraft);
                      if (val !== camera.requested_controls.gain) {
                        void runPatch({controls: {auto_gain: false, gain: val}});
                      }
                    }
                  }}
                />
              </div>
            )}
          </div>
        )}

        {/* Explicit Requested vs Actual Control Readback */}
        <table className="readback-table">
          <thead>
            <tr>
              <th scope="col">Control</th>
              <th scope="col">Requested</th>
              <th scope="col">Actual Readback</th>
            </tr>
          </thead>
          <tbody>
            <tr className={camera.exposure_ignored ? 'readback-mismatch' : undefined}>
              <td>Exposure</td>
              <td className="mono">
                {camera.requested_controls.auto_exposure
                  ? 'Auto'
                  : `${camera.requested_controls.exposure_ms.toFixed(1)} ms`}
              </td>
              <td className="mono">
                {camera.actual_controls.auto_exposure
                  ? 'Auto'
                  : `${camera.actual_controls.exposure_ms.toFixed(1)} ms`}
                {camera.exposure_ignored ? ' (IGNORED)' : ''}
              </td>
            </tr>
            <tr className={camera.gain_ignored ? 'readback-mismatch' : undefined}>
              <td>Gain (raw)</td>
              <td className="mono">
                {camera.requested_controls.auto_gain
                  ? 'Auto'
                  : `${gainStep < 1 ? camera.requested_controls.gain.toFixed(1) : Math.round(camera.requested_controls.gain)}`}
              </td>
              <td className="mono">
                {camera.actual_controls.auto_gain
                  ? 'Auto'
                  : `${gainStep < 1 ? camera.actual_controls.gain.toFixed(1) : Math.round(camera.actual_controls.gain)}`}
                {camera.gain_ignored ? ' (IGNORED)' : ''}
              </td>
            </tr>
          </tbody>
        </table>
      </fieldset>

      {/* Dashboard Stream Bandwidth Controls */}
      <fieldset className="fieldset-box">
        <legend>Dashboard Stream Bandwidth (JPEG over Wire)</legend>

        <div className="row-between">
          <button
            id={streamEnabledId}
            type="button"
            className={streamEnabled ? 'btn' : 'btn btn-primary'}
            aria-pressed={!streamEnabled}
            disabled={disabled || busy}
            onClick={() =>
              void runPatch({stream: {enabled: !streamEnabled}})
            }
          >
            {streamEnabled ? <IconPause size={15} /> : <IconPlay size={15} />}
            <span>
              {streamEnabled
                ? 'Pause Stream (Zero Radio BW)'
                : 'Resume Video Stream'}
            </span>
          </button>

          <StatusBadge
            severity={
              !streamEnabled
                ? 'neutral'
                : totalBandwidthKbps > bandwidthCapKbps * BANDWIDTH_FAULT_RATIO
                  ? 'fault'
                  : totalBandwidthKbps > bandwidthCapKbps * BANDWIDTH_WARN_RATIO
                    ? 'warn'
                    : 'ok'
            }
            label={
              !streamEnabled
                ? 'STREAM PAUSED (0 kbps)'
                : `${Math.round(camera.estimated_bitrate_kbps)} kbps (Rig ${Math.round(totalBandwidthKbps)} / ${bandwidthCapKbps} kbps)`
            }
          />
        </div>

        <span className="field-hint">
          {streamEnabled
            ? 'Pausing or shrinking dashboard JPEG video saves FMS radio bandwidth; AprilTag detection & NT4 publishing ALWAYS run at full sensor resolution.'
            : 'Dashboard video is paused (~0 kbps radio use). AprilTag detection, pose fusion, and NetworkTables 4 publishing are still running live!'}
        </span>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor={scaleId}>Stream Resolution Scale</label>
            <output htmlFor={scaleId} className="mono">
              {Math.round(camera.stream.scale * 100)}%
            </output>
          </div>
          <span className="field-hint">
            Shrinks dashboard video frames to stay well under the FRC field radio cap.
          </span>
          <select
            id={scaleId}
            className="field-select mono"
            disabled={disabled || busy || !streamEnabled}
            value={String(camera.stream.scale)}
            onChange={(e) =>
              void runPatch({stream: {scale: Number(e.target.value)}})
            }
          >
            <option value="0.25">25% (Lowest bandwidth)</option>
            <option value="0.5">50% (Recommended for field)</option>
            <option value="0.75">75% (Pit tuning)</option>
            <option value="1">100% (Full native preview)</option>
          </select>
        </div>

        <div className="grid-2">
          <div className="field-group">
            <div className="field-label">
              <label htmlFor={maxFpsId}>Max Stream FPS</label>
              <output htmlFor={maxFpsId} className="mono">
                {maxFpsDraft} fps
              </output>
            </div>
            <input
              id={maxFpsId}
              type="range"
              className="field-range"
              min={MIN_STREAM_FPS}
              max={MAX_STREAM_FPS}
              step={STREAM_FPS_STEP}
              value={maxFpsDraft}
              disabled={disabled || !streamEnabled}
              onPointerDown={() => {
                draggingFieldRef.current = 'fps';
              }}
              onChange={(e) => setMaxFpsDraft(Number(e.target.value))}
              onPointerUp={() => {
                draggingFieldRef.current = null;
                if (maxFpsDraft !== camera.stream.max_fps) {
                  void runPatch({stream: {max_fps: maxFpsDraft}});
                }
              }}
              onKeyUp={() => {
                if (maxFpsDraft !== camera.stream.max_fps) {
                  void runPatch({stream: {max_fps: maxFpsDraft}});
                }
              }}
              onBlur={() => {
                if (draggingFieldRef.current === 'fps') {
                  draggingFieldRef.current = null;
                  if (maxFpsDraft !== camera.stream.max_fps) {
                    void runPatch({stream: {max_fps: maxFpsDraft}});
                  }
                }
              }}
            />
          </div>

          <div className="field-group">
            <div className="field-label">
              <label htmlFor={qualityId}>JPEG Quality</label>
              <output htmlFor={qualityId} className="mono">
                {qualityDraft}%
              </output>
            </div>
            <input
              id={qualityId}
              type="range"
              className="field-range"
              min={MIN_JPEG_QUALITY}
              max={MAX_JPEG_QUALITY}
              step={JPEG_QUALITY_STEP}
              value={qualityDraft}
              disabled={disabled || !streamEnabled}
              onPointerDown={() => {
                draggingFieldRef.current = 'quality';
              }}
              onChange={(e) => setQualityDraft(Number(e.target.value))}
              onPointerUp={() => {
                draggingFieldRef.current = null;
                if (qualityDraft !== camera.stream.quality) {
                  void runPatch({stream: {quality: qualityDraft}});
                }
              }}
              onKeyUp={() => {
                if (qualityDraft !== camera.stream.quality) {
                  void runPatch({stream: {quality: qualityDraft}});
                }
              }}
              onBlur={() => {
                if (draggingFieldRef.current === 'quality') {
                  draggingFieldRef.current = null;
                  if (qualityDraft !== camera.stream.quality) {
                    void runPatch({stream: {quality: qualityDraft}});
                  }
                }
              }}
            />
          </div>
        </div>
      </fieldset>
    </div>
  );
}
