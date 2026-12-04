import {useEffect, useRef} from 'react';
import type {OverlayOptions, StreamPacket} from '../types';

interface Props {
  packet: StreamPacket | null;
  overlays: OverlayOptions;
  selectedTagId: number | null;
  onSelectTag: (id: number | null) => void;
  onToggleOverlay: (key: keyof OverlayOptions) => void;
  onCaptureSnapshot: () => void;
}

export function CameraViewport({
  packet,
  overlays,
  selectedTagId,
  onSelectTag,
  onToggleOverlay,
  onCaptureSnapshot,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgDataRef = useRef<ImageData | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !packet) return;
    const {width, height, pixels} = packet;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      imgDataRef.current = null;
    }
    const ctx = canvas.getContext('2d', {alpha: false});
    if (!ctx) return;
    if (!imgDataRef.current) {
      imgDataRef.current = ctx.createImageData(width, height);
    }
    const rgba = imgDataRef.current.data;
    const n = width * height;
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const g = pixels[i];
      rgba[j] = g;
      rgba[j + 1] = g;
      rgba[j + 2] = g;
      rgba[j + 3] = 255;
    }
    ctx.putImageData(imgDataRef.current, 0, 0);
  }, [packet]);

  const w = packet?.width ?? 1280;
  const h = packet?.height ?? 720;
  const tags = packet?.result.tags ?? [];
  const objects = packet?.result.objects ?? [];

  return (
    <section className="panel viewport-panel" aria-labelledby="viewport-heading">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 id="viewport-heading">Live Detection Stream</h2>
          {packet && (
            <span className="meta-pill">
              {w} &times; {h} &middot; {packet.result.backend}
              {packet.result.tracked_with_esm ? ' (ESM lock)' : ''}
            </span>
          )}
        </div>
        <div className="toolbar">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onCaptureSnapshot}
          >
            Capture Snapshot
          </button>
        </div>
      </div>

      <div className="overlay-bar" role="group" aria-label="Detection overlays">
        {(
          [
            ['showQuads', 'Tag Quads'],
            ['showTagIds', 'Tag IDs'],
            ['showCornerIndices', 'Corners 0–3'],
            ['showRejected', 'Rejected'],
            ['showObjects', 'Objects'],
            ['showCrosshair', 'Reticle'],
          ] as [keyof OverlayOptions, string][]
        ).map(([key, label]) => (
          <label key={key} className="inline-check" htmlFor={`ov-${key}`}>
            <input
              id={`ov-${key}`}
              type="checkbox"
              checked={overlays[key]}
              onChange={() => onToggleOverlay(key)}
            />
            <span>{label}</span>
          </label>
        ))}
      </div>

      <div className="viewport-stage">
        <canvas
          ref={canvasRef}
          className="viewport-canvas"
          aria-label="Live grayscale camera stream"
        />
        {!packet && (
          <div className="viewport-empty">
            <p>Connecting to live vision stream&hellip;</p>
          </div>
        )}
        <svg
          className="viewport-overlay"
          viewBox={`0 0 ${w} ${h}`}
          role="img"
          aria-label={`Camera detection overlay showing ${tags.length} AprilTags and ${objects.length} objects`}
        >
          {overlays.showCrosshair && (
            <g className="reticle" aria-hidden="true">
              <line x1={w / 2 - 22} y1={h / 2} x2={w / 2 + 22} y2={h / 2} />
              <line x1={w / 2} y1={h / 2 - 22} x2={w / 2} y2={h / 2 + 22} />
              <circle cx={w / 2} cy={h / 2} r={8} />
            </g>
          )}

          {overlays.showObjects &&
            objects.map((obj, idx) => {
              const [x, y, bw, bh] = obj.bbox_px;
              return (
                <g key={`obj-${obj.id}-${idx}`} className="det-object">
                  <rect x={x} y={y} width={bw} height={bh} rx={6} />
                  <rect
                    x={x}
                    y={Math.max(0, y - 24)}
                    width={Math.max(118, obj.label.length * 9 + 52)}
                    height={22}
                    rx={4}
                    className="det-object-pill"
                  />
                  <text x={x + 7} y={Math.max(16, y - 8)} className="det-object-label">
                    {obj.label} {(obj.confidence * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}

          {tags.map((tag, idx) => {
            if (!tag.valid && !overlays.showRejected) return null;
            const c = tag.corners_px;
            if (c.length < 8) return null;
            const pts = `${c[0]},${c[1]} ${c[2]},${c[3]} ${c[4]},${c[5]} ${c[6]},${c[7]}`;
            const isSelected = selectedTagId === tag.tag_id;
            const cls = tag.valid
              ? isSelected
                ? 'det-tag det-tag-selected'
                : 'det-tag det-tag-valid'
              : 'det-tag det-tag-rejected';
            return (
              <g
                key={`tag-${tag.tag_id}-${idx}`}
                className={cls}
                onClick={() =>
                  onSelectTag(isSelected ? null : tag.tag_id)
                }
              >
                {overlays.showQuads && <polygon points={pts} />}
                {overlays.showCornerIndices &&
                  [0, 1, 2, 3].map((ci) => (
                    <g key={ci}>
                      <circle cx={c[ci * 2]} cy={c[ci * 2 + 1]} r={4} />
                      <text
                        x={c[ci * 2] + 6}
                        y={c[ci * 2 + 1] - 5}
                        className="corner-idx"
                      >
                        {ci}
                      </text>
                    </g>
                  ))}
                {overlays.showTagIds && (
                  <g>
                    <rect
                      x={tag.center_px[0] - 28}
                      y={tag.center_px[1] - 13}
                      width={56}
                      height={26}
                      rx={6}
                      className="tag-badge-bg"
                    />
                    <text
                      x={tag.center_px[0]}
                      y={tag.center_px[1] + 5}
                      textAnchor="middle"
                      className="tag-badge-text"
                    >
                      #{tag.tag_id}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </section>
  );
}
