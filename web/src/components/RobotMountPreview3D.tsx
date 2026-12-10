import {useEffect, useRef, useState, type PointerEvent} from 'react';
import {
  MOUNT_VIEW_PRESETS,
  renderRobotMount3D,
  type MountPosePreview,
  type MountViewPresetId,
  type OrbitCameraAngles,
} from '../render/robotMountCanvas';

const ORBIT_SENSITIVITY_DEG_PER_PX = 0.55;
const MIN_ELEVATION_DEG = -10;
const MAX_ELEVATION_DEG = 89;

interface RobotMountPreview3DProps {
  mount: MountPosePreview | null;
}

export function RobotMountPreview3D({mount}: RobotMountPreview3DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    startAngles: OrbitCameraAngles;
  } | null>(null);

  const [activePreset, setActivePreset] = useState<MountViewPresetId | null>('iso');
  const [angles, setAngles] = useState<OrbitCameraAngles>(MOUNT_VIEW_PRESETS.iso.angles);
  const [themeTick, setThemeTick] = useState(0);

  // Re-render when light/dark theme toggles on <html data-theme="...">
  useEffect(() => {
    if (typeof MutationObserver === 'undefined') return;
    const observer = new MutationObserver(() => setThemeTick((t) => t + 1));
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
    return () => observer.disconnect();
  }, []);

  // Re-render on mount/angle/theme changes or container resize
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    renderRobotMount3D(canvas, mount, angles);

    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => {
      renderRobotMount3D(canvas, mount, angles);
    });
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [mount, angles, themeTick]);

  function handlePointerDown(e: PointerEvent<HTMLCanvasElement>) {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startAngles: angles,
    };
  }

  function handlePointerMove(e: PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    setActivePreset(null);
    setAngles({
      azimuth_deg: drag.startAngles.azimuth_deg - dx * ORBIT_SENSITIVITY_DEG_PER_PX,
      elevation_deg: Math.max(
        MIN_ELEVATION_DEG,
        Math.min(
          MAX_ELEVATION_DEG,
          drag.startAngles.elevation_deg + dy * ORBIT_SENSITIVITY_DEG_PER_PX,
        ),
      ),
    });
  }

  function handlePointerUp(e: PointerEvent<HTMLCanvasElement>) {
    if (dragRef.current?.pointerId === e.pointerId) {
      dragRef.current = null;
    }
  }

  return (
    <div className="mount-preview-card">
      <div className="mount-preview-header">
        <div className="mount-axis-legend" aria-label="WPILib NWU axis legend">
          <span className="mount-legend-item">
            <span className="mount-dot mount-dot-x" aria-hidden="true" />
            +X Fwd
          </span>
          <span className="mount-legend-item">
            <span className="mount-dot mount-dot-y" aria-hidden="true" />
            +Y Left
          </span>
          <span className="mount-legend-item">
            <span className="mount-dot mount-dot-z" aria-hidden="true" />
            +Z Up
          </span>
        </div>

        <div className="mount-view-presets" role="group" aria-label="3D preview camera angle">
          {(Object.keys(MOUNT_VIEW_PRESETS) as MountViewPresetId[]).map((presetId) => {
            const preset = MOUNT_VIEW_PRESETS[presetId];
            return (
              <button
                key={presetId}
                type="button"
                className={`mount-preset-btn ${activePreset === presetId ? 'mount-preset-btn-active' : ''}`}
                aria-pressed={activePreset === presetId}
                onClick={() => {
                  setActivePreset(presetId);
                  setAngles(preset.angles);
                }}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="mount-preview-stage">
        <canvas
          ref={canvasRef}
          className="mount-preview-canvas"
          role="img"
          aria-label={
            mount
              ? `Interactive 3D preview of camera mounted at X ${mount.x_m.toFixed(2)} m, Y ${mount.y_m.toFixed(2)} m, Z ${mount.z_m.toFixed(2)} m, Roll ${mount.roll_deg.toFixed(1)} deg, Pitch ${mount.pitch_deg.toFixed(1)} deg, Yaw ${mount.yaw_deg.toFixed(1)} deg`
              : 'Interactive 3D robot chassis reference preview'
          }
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />
        <span className="mount-preview-hint" aria-hidden="true">
          {mount ? 'Drag to orbit' : 'Enter valid values to preview camera'}
        </span>
      </div>
    </div>
  );
}
