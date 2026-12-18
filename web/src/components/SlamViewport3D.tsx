import {
  useEffect,
  useId,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  observeCanvasCssSize,
  resolveCanvasDpr,
  syncCanvasBackingStore,
  type CanvasLogicalSize,
} from '../render/canvasMetrics';
import {
  parseGlbFieldMesh,
  type FieldMesh3d,
} from '../render/gltfMesh3d';
import {
  createSlamCameraPreset,
  DEFAULT_SLAM_POINT_SIZE_PX,
  fieldMeshOpacityForMode,
  MAX_SLAM_POINT_SIZE_PX,
  MIN_SLAM_POINT_SIZE_PX,
  orbitCamera,
  panCamera,
  renderSlamCloud2dFallback,
  SlamWebGl2Renderer,
  zoomCamera,
  type SlamCameraPreset,
  type SlamCameraState,
  type SlamColorMode,
  type SlamFieldMeshMode,
  type SlamRendererBackend,
} from '../render/slamCloud3d';
import type {VisionStore} from '../store/visionStore';
import {DEFAULT_SLAM_MIN_OBSTACLE_Z_M, type AppSnapshot, type SlamFrameMode} from '../types';

interface SlamViewport3DProps {
  snapshot: AppSnapshot;
  store: VisionStore;
  theme: 'light' | 'dark';
}

const MIN_VIEWPORT_WIDTH_PX = 480;
const MIN_VIEWPORT_HEIGHT_PX = 260;
const FALLBACK_VIEWPORT_WIDTH_PX = 900;
const FALLBACK_VIEWPORT_HEIGHT_PX = 480;
const POINT_SIZE_STEP_PX = 0.5;
const SECONDARY_MOUSE_BUTTON = 2;
const MIDDLE_MOUSE_BUTTON = 1;

const CAMERA_PRESET_BUTTONS: ReadonlyArray<{id: SlamCameraPreset; label: string}> = [
  {id: 'orbit', label: 'Orbit'},
  {id: 'top_down', label: 'Top-Down'},
  {id: 'chase', label: 'Chase Robot'},
  {id: 'reset', label: 'Reset View'},
];

const COLOR_MODE_OPTIONS: ReadonlyArray<{value: SlamColorMode; label: string}> = [
  {value: 'rgb', label: 'Camera RGB'},
  {value: 'height', label: 'Height (Turbo)'},
  {value: 'confidence', label: 'Confidence'},
];

const FIELD_MESH_MODE_OPTIONS: ReadonlyArray<{value: SlamFieldMeshMode; label: string}> = [
  {value: 'off', label: '3D Field: Off'},
  {value: 'ghost', label: '3D Field: 35% Ghost'},
  {value: 'solid', label: '3D Field: 85% Solid'},
];

export function SlamViewport3D({snapshot, store, theme}: SlamViewport3DProps) {
  const colorSelectId = useId();
  const fieldMeshSelectId = useId();
  const pointSizeId = useId();
  const hideFloorId = useId();
  const frustumsId = useId();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const logicalSizeRef = useRef<CanvasLogicalSize>({
    width: FALLBACK_VIEWPORT_WIDTH_PX,
    height: FALLBACK_VIEWPORT_HEIGHT_PX,
  });

  const frameMode: SlamFrameMode =
    snapshot.slam?.frame_mode === 'local_camera' ? 'local_camera' : 'field';
  const activeFieldMeshName = snapshot.field_3d?.active_mesh ?? '';

  const [activePreset, setActivePreset] = useState<Exclude<SlamCameraPreset, 'reset'>>('orbit');
  const [colorMode, setColorMode] = useState<SlamColorMode>('rgb');
  const [fieldMeshMode, setFieldMeshMode] = useState<SlamFieldMeshMode>('ghost');
  const [pointSizePx, setPointSizePx] = useState<number>(DEFAULT_SLAM_POINT_SIZE_PX);
  const [hideFloor, setHideFloor] = useState<boolean>(frameMode === 'field');
  const [showFrustums, setShowFrustums] = useState<boolean>(true);
  const [backend, setBackend] = useState<SlamRendererBackend>('webgl2');

  const cameraRef = useRef<SlamCameraState>(
    createSlamCameraPreset('orbit', frameMode, snapshot.field, snapshot.fusion),
  );
  const chaseActiveRef = useRef<boolean>(false);
  const needsRedrawRef = useRef<boolean>(true);
  const prevFrameModeRef = useRef<SlamFrameMode>(frameMode);
  const resolvedMeshCacheRef = useRef<{
    cacheKey: string;
    mesh: FieldMesh3d | null;
  } | null>(null);

  const snapRef = useRef(snapshot);
  snapRef.current = snapshot;
  const themeRef = useRef(theme);
  themeRef.current = theme;
  const colorModeRef = useRef(colorMode);
  colorModeRef.current = colorMode;
  const fieldMeshModeRef = useRef(fieldMeshMode);
  fieldMeshModeRef.current = fieldMeshMode;
  const pointSizeRef = useRef(pointSizePx);
  pointSizeRef.current = pointSizePx;
  const hideFloorRef = useRef(hideFloor);
  hideFloorRef.current = hideFloor;
  const showFrustumsRef = useRef(showFrustums);
  showFrustumsRef.current = showFrustums;

  // Drag interaction state kept strictly outside React state for 60 FPS orbiting/panning.
  const dragRef = useRef<{
    pointerId: number;
    mode: 'orbit' | 'pan';
    lastX: number;
    lastY: number;
  } | null>(null);

  // Re-frame camera cleanly when SLAM transitions between field and local_camera modes.
  useEffect(() => {
    if (prevFrameModeRef.current !== frameMode) {
      prevFrameModeRef.current = frameMode;
      setHideFloor(frameMode === 'field');
      cameraRef.current = createSlamCameraPreset(
        activePreset,
        frameMode,
        snapRef.current.field,
        snapRef.current.fusion,
      );
      needsRedrawRef.current = true;
    }
  }, [frameMode, activePreset]);

  useEffect(() => {
    needsRedrawRef.current = true;
  }, [
    colorMode,
    fieldMeshMode,
    pointSizePx,
    hideFloor,
    showFrustums,
    theme,
    snapshot.field,
    snapshot.fusion,
    snapshot.cameras,
    snapshot.slam?.config.min_obstacle_z_m,
    activeFieldMeshName,
  ]);

  // Fetch active CAD `.glb` binary lazily into VisionStore's off-React cache when selected.
  useEffect(() => {
    if (!activeFieldMeshName || fieldMeshMode === 'off') return;
    void store.fetchActiveFieldMeshGlb(activeFieldMeshName);
  }, [activeFieldMeshName, fieldMeshMode, store]);

  // Attach non-passive wheel zoom listener so scrolling zooms the 3D scene instead of the page.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      cameraRef.current = zoomCamera(cameraRef.current, ev.deltaY);
      needsRedrawRef.current = true;
    };
    canvas.addEventListener('wheel', onWheel, {passive: false});
    return () => {
      canvas.removeEventListener('wheel', onWheel);
    };
  }, []);

  // Main WebGL2 (or Canvas 2D software fallback) render loop.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let glRenderer = SlamWebGl2Renderer.tryCreate(canvas);
    let ctx2d: CanvasRenderingContext2D | null = null;
    if (glRenderer) {
      setBackend('webgl2');
    } else {
      ctx2d = canvas.getContext('2d', {alpha: false});
      setBackend('canvas2d');
    }

    const onContextLost = (ev: Event) => {
      ev.preventDefault();
      glRenderer?.destroy();
      glRenderer = null;
      ctx2d = canvas.getContext('2d', {alpha: false});
      setBackend('canvas2d');
      needsRedrawRef.current = true;
    };
    canvas.addEventListener('webglcontextlost', onContextLost);

    const disconnectResize = observeCanvasCssSize(
      canvas,
      MIN_VIEWPORT_WIDTH_PX,
      MIN_VIEWPORT_HEIGHT_PX,
      FALLBACK_VIEWPORT_WIDTH_PX,
      FALLBACK_VIEWPORT_HEIGHT_PX,
      (nextSize) => {
        logicalSizeRef.current = nextSize;
        needsRedrawRef.current = true;
      },
    );

    const unsubscribeSlam = store.subscribeSlam(() => {
      needsRedrawRef.current = true;
    });
    const unsubscribeFieldMesh = store.subscribeFieldMesh(() => {
      needsRedrawRef.current = true;
    });

    let rafId = 0;
    let lastLogicalW = -1;
    let lastLogicalH = -1;
    let lastDpr = -1;
    let lastSlamSeq = -1;
    let lastFieldMeshSeq = -1;
    let lastFusionRef: unknown = null;

    const tick = () => {
      rafId = window.requestAnimationFrame(tick);

      const {width: logicalW, height: logicalH} = logicalSizeRef.current;
      const dpr = resolveCanvasDpr();
      const slamSeq = store.getSlamBufferSeq();
      const fieldMeshSeq = store.getFieldMeshSeq();
      const snap = snapRef.current;
      const fusion = store.getLatestFusion() ?? snap.fusion;
      const cloud = store.getSlamCloud();
      const grid = store.getSlamGrid();

      const resolvedMode: SlamFrameMode =
        cloud && cloud.frame_mode !== 'inactive'
          ? cloud.frame_mode
          : snap.slam?.frame_mode === 'local_camera'
            ? 'local_camera'
            : 'field';

      const resized =
        logicalW !== lastLogicalW || logicalH !== lastLogicalH || dpr !== lastDpr;
      const fusionChanged = fusion !== lastFusionRef;
      const slamChanged = slamSeq !== lastSlamSeq;
      const fieldMeshChanged = fieldMeshSeq !== lastFieldMeshSeq;

      if (chaseActiveRef.current && fusionChanged && resolvedMode === 'field' && fusion?.valid) {
        cameraRef.current = createSlamCameraPreset('chase', resolvedMode, snap.field, fusion);
        needsRedrawRef.current = true;
      }

      if (!needsRedrawRef.current && !resized && !slamChanged && !fieldMeshChanged && !fusionChanged) {
        return;
      }

      const seenTagIds = new Set<number>();
      for (const pose of fusion?.per_camera_poses ?? []) {
        for (const id of pose.visible_tag_ids ?? []) seenTagIds.add(id);
      }

      const meshMode = fieldMeshModeRef.current;
      const meshName = snap.field_3d?.active_mesh ?? '';
      const hasGlb = meshName.length > 0;
      const fieldOpacity =
        resolvedMode === 'field' && hasGlb ? fieldMeshOpacityForMode(meshMode) : 0;
      let fieldMesh: FieldMesh3d | null = null;
      if (fieldOpacity > 0 && hasGlb) {
        const glbBuf = store.getCachedFieldMeshGlb(meshName);
        if (glbBuf) {
          const fieldKey = `${snap.field.name}:${snap.field.length_m}:${snap.field.width_m}:${snap.field.origin_convention ?? ''}`;
          const cacheKey = `${fieldKey}|${meshName}|${fieldMeshSeq}`;
          if (resolvedMeshCacheRef.current?.cacheKey !== cacheKey) {
            resolvedMeshCacheRef.current = {
              cacheKey,
              mesh: parseGlbFieldMesh(glbBuf, snap.field),
            };
          }
          fieldMesh = resolvedMeshCacheRef.current.mesh;
        }
      }

      const renderOpts = {
        theme: themeRef.current,
        colorMode: colorModeRef.current,
        pointSizePx: pointSizeRef.current,
        logicalWidth: logicalW,
        logicalHeight: logicalH,
        dpr,
        seenTagIds,
        trail: grid?.trail,
        fieldMesh,
        fieldOpacity,
        hideFloor: hideFloorRef.current,
        minObstacleZM: snap.slam?.config.min_obstacle_z_m ?? DEFAULT_SLAM_MIN_OBSTACLE_Z_M,
        cameras: snap.cameras,
        showFrustums: showFrustumsRef.current,
      };

      if (glRenderer) {
        glRenderer.render(
          cameraRef.current,
          cloud,
          resolvedMode,
          snap.field,
          fusion,
          renderOpts,
        );
      } else if (ctx2d) {
        if (resized) {
          syncCanvasBackingStore(canvas, ctx2d, logicalW, logicalH, dpr);
        } else {
          ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
        renderSlamCloud2dFallback(
          ctx2d,
          cameraRef.current,
          cloud,
          resolvedMode,
          snap.field,
          fusion,
          renderOpts,
        );
      }

      needsRedrawRef.current = false;
      lastLogicalW = logicalW;
      lastLogicalH = logicalH;
      lastDpr = dpr;
      lastSlamSeq = slamSeq;
      lastFieldMeshSeq = fieldMeshSeq;
      lastFusionRef = fusion;
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      unsubscribeSlam();
      unsubscribeFieldMesh();
      disconnectResize();
      canvas.removeEventListener('webglcontextlost', onContextLost);
      glRenderer?.destroy();
    };
  }, [store]);

  function handlePresetClick(preset: SlamCameraPreset) {
    const resolved = preset === 'reset' ? 'orbit' : preset;
    setActivePreset(resolved);
    chaseActiveRef.current = resolved === 'chase';
    const fusion = store.getLatestFusion() ?? snapshot.fusion;
    cameraRef.current = createSlamCameraPreset(preset, frameMode, snapshot.field, fusion);
    needsRedrawRef.current = true;
  }

  function handlePointerDown(ev: ReactPointerEvent<HTMLCanvasElement>) {
    const isPan =
      ev.shiftKey ||
      ev.button === SECONDARY_MOUSE_BUTTON ||
      ev.button === MIDDLE_MOUSE_BUTTON;
    dragRef.current = {
      pointerId: ev.pointerId,
      mode: isPan ? 'pan' : 'orbit',
      lastX: ev.clientX,
      lastY: ev.clientY,
    };
    chaseActiveRef.current = false;
    try {
      ev.currentTarget.setPointerCapture(ev.pointerId);
    } catch {
      // Ignore synthetic/non-capturable pointer events
    }
  }

  function handlePointerMove(ev: ReactPointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== ev.pointerId) return;
    const dx = ev.clientX - drag.lastX;
    const dy = ev.clientY - drag.lastY;
    drag.lastX = ev.clientX;
    drag.lastY = ev.clientY;
    if (dx === 0 && dy === 0) return;

    cameraRef.current =
      drag.mode === 'pan'
        ? panCamera(cameraRef.current, dx, dy)
        : orbitCamera(cameraRef.current, dx, dy);
    needsRedrawRef.current = true;
  }

  function handlePointerUp(ev: ReactPointerEvent<HTMLCanvasElement>) {
    if (dragRef.current?.pointerId === ev.pointerId) {
      dragRef.current = null;
      try {
        ev.currentTarget.releasePointerCapture(ev.pointerId);
      } catch {
        // Ignore release errors
      }
    }
  }

  const voxelCount = snapshot.slam?.voxel_count ?? store.getSlamCloud()?.point_count ?? 0;
  const hasActiveGlb = activeFieldMeshName.length > 0;
  const fieldMeshSelectDisabled = frameMode === 'local_camera' || !hasActiveGlb;

  return (
    <div className="slam-viewport-3d">
      <canvas
        ref={canvasRef}
        className="field-canvas slam-canvas-3d"
        role="img"
        aria-label={`Interactive 3D SLAM voxel point cloud on ${snapshot.field.name}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onContextMenu={(e) => e.preventDefault()}
      />

      {/* Non-flow top-left camera preset & shading controls (zero layout shift) */}
      <div className="slam-3d-overlay-top">
        <div className="seg-group slam-3d-presets" role="group" aria-label="3D camera presets">
          {CAMERA_PRESET_BUTTONS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="seg-btn slam-3d-preset-btn"
              aria-pressed={p.id !== 'reset' ? activePreset === p.id : undefined}
              onClick={() => handlePresetClick(p.id)}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="slam-3d-shading">
          <label className="visually-hidden" htmlFor={fieldMeshSelectId}>
            3D field mesh overlay
          </label>
          <select
            id={fieldMeshSelectId}
            className="field-select slam-3d-select"
            value={hasActiveGlb ? fieldMeshMode : 'off'}
            disabled={fieldMeshSelectDisabled}
            title={
              !hasActiveGlb
                ? 'Select or upload a .glb CAD model in Setup & Testing'
                : frameMode === 'local_camera'
                  ? '3D Field overlay requires Field NWU localization'
                  : 'Overlay 3D FRC field .glb model to compare against SLAM voxels'
            }
            onChange={(e) => setFieldMeshMode(e.target.value as SlamFieldMeshMode)}
          >
            {hasActiveGlb ? (
              FIELD_MESH_MODE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))
            ) : (
              <option value="off">3D Field: No .glb</option>
            )}
          </select>

          <label className="visually-hidden" htmlFor={colorSelectId}>
            Point cloud color mode
          </label>
          <select
            id={colorSelectId}
            className="field-select slam-3d-select"
            value={colorMode}
            onChange={(e) => setColorMode(e.target.value as SlamColorMode)}
          >
            {COLOR_MODE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <label className="slam-3d-toggle" htmlFor={hideFloorId} title="Hide voxels below Floor Slice Z on GPU">
            <input
              id={hideFloorId}
              type="checkbox"
              checked={hideFloor}
              onChange={(e) => setHideFloor(e.target.checked)}
            />
            <span>Hide Floor</span>
          </label>

          <label className="slam-3d-toggle" htmlFor={frustumsId} title="Show 3D camera FOV frustums attached to robot pose">
            <input
              id={frustumsId}
              type="checkbox"
              checked={showFrustums}
              disabled={frameMode === 'local_camera'}
              onChange={(e) => setShowFrustums(e.target.checked)}
            />
            <span>Frustums</span>
          </label>

          <label className="slam-3d-size-control" htmlFor={pointSizeId}>
            <span className="slam-3d-size-label">Pt</span>
            <input
              id={pointSizeId}
              type="range"
              min={MIN_SLAM_POINT_SIZE_PX}
              max={MAX_SLAM_POINT_SIZE_PX}
              step={POINT_SIZE_STEP_PX}
              value={pointSizePx}
              aria-label="3D point size"
              onChange={(e) => setPointSizePx(Number(e.target.value))}
            />
            <span className="mono slam-3d-size-val">{pointSizePx.toFixed(1)}</span>
          </label>
        </div>
      </div>

      {/* Non-flow bottom-left compact interaction hint & renderer readout */}
      <div className="slam-3d-overlay-bottom mono" aria-hidden="true">
        <span>{backend === 'webgl2' ? 'WebGL2' : '2D Fallback'}</span>
        <span>·</span>
        <span>{voxelCount.toLocaleString()} pts</span>
        {frameMode === 'field' && hasActiveGlb && fieldMeshMode !== 'off' && (
          <>
            <span>·</span>
            <span>{activeFieldMeshName}</span>
          </>
        )}
        <span>·</span>
        <span>Drag: orbit · Shift/Right-drag: pan · Scroll: zoom</span>
      </div>
    </div>
  );
}
