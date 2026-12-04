import type {FieldSpec, Pose2d, PoseEstimate, TagDetection} from '../types';

interface Props {
  field: FieldSpec | null;
  pose: PoseEstimate | null;
  truth?: Pose2d;
  tags: TagDetection[];
  selectedTagId: number | null;
}

export function FieldMap({field, pose, truth, tags, selectedTagId}: Props) {
  const len = field?.length_m ?? 16.541;
  const wid = field?.width_m ?? 8.069;
  const pad = 0.65;

  // Map field NWU (x right, y up) to SVG (x right, y down)
  const sx = (x: number) => x + pad;
  const sy = (y: number) => wid - y + pad;
  const vbW = len + pad * 2;
  const vbH = wid + pad * 2;

  const validTagIds = new Set(tags.filter((t) => t.valid).map((t) => t.tag_id));
  const posErrCm =
    pose?.valid && truth
      ? Math.hypot(pose.x_m - truth.x_m, pose.y_m - truth.y_m) * 100
      : null;

  return (
    <section className="panel field-panel" aria-labelledby="field-heading">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 id="field-heading">Field Localization</h2>
          <span className="meta-pill">{field?.name ?? 'Loading field…'}</span>
        </div>
        {posErrCm !== null && (
          <span className="meta-pill meta-pill-good">
            Err {posErrCm.toFixed(1)} cm
          </span>
        )}
      </div>

      <svg
        className="field-svg"
        viewBox={`0 0 ${vbW} ${vbH}`}
        role="img"
        aria-label="2D top-down FRC field map showing AprilTags and localized robot pose"
      >
        {/* Field perimeter & grid */}
        <rect
          x={pad}
          y={pad}
          width={len}
          height={wid}
          rx={0.18}
          className="field-floor"
        />
        <line
          x1={sx(len / 2)}
          y1={sy(0)}
          x2={sx(len / 2)}
          y2={sy(wid)}
          className="field-centerline"
        />
        {[2, 4, 6, 8, 10, 12, 14].map((gx) => (
          <line
            key={gx}
            x1={sx(gx)}
            y1={sy(0)}
            x2={sx(gx)}
            y2={sy(wid)}
            className="field-grid"
          />
        ))}
        {[2, 4, 6].map((gy) => (
          <line
            key={gy}
            x1={sx(0)}
            y1={sy(gy)}
            x2={sx(len)}
            y2={sy(gy)}
            className="field-grid"
          />
        ))}

        {/* Sightlines from estimated pose to detected AprilTags */}
        {pose?.valid &&
          field?.tags
            .filter((ft) => validTagIds.has(ft.id))
            .map((ft) => (
              <line
                key={`ray-${ft.id}`}
                x1={sx(pose.x_m)}
                y1={sy(pose.y_m)}
                x2={sx(ft.x_m)}
                y2={sy(ft.y_m)}
                className={
                  selectedTagId === ft.id ? 'field-ray field-ray-selected' : 'field-ray'
                }
              />
            ))}

        {/* Field AprilTags */}
        {field?.tags.map((ft) => {
          const seen = validTagIds.has(ft.id);
          const nx = Math.cos(ft.yaw_rad) * 0.32;
          const ny = Math.sin(ft.yaw_rad) * 0.32;
          return (
            <g key={`ft-${ft.id}`} className={seen ? 'field-tag field-tag-seen' : 'field-tag'}>
              <line
                x1={sx(ft.x_m)}
                y1={sy(ft.y_m)}
                x2={sx(ft.x_m + nx)}
                y2={sy(ft.y_m + ny)}
                className="field-tag-normal"
              />
              <circle cx={sx(ft.x_m)} cy={sy(ft.y_m)} r={seen ? 0.22 : 0.14} />
              <text
                x={sx(ft.x_m)}
                y={sy(ft.y_m) - 0.28}
                textAnchor="middle"
                className="field-tag-label"
              >
                {ft.id}
              </text>
            </g>
          );
        })}

        {/* Ground-truth robot ghost (synthetic / sim mode) */}
        {truth && (
          <g
            transform={`translate(${sx(truth.x_m)} ${sy(truth.y_m)}) rotate(${
              (-truth.yaw_rad * 180) / Math.PI
            })`}
            className="field-robot-truth"
          >
            <rect x={-0.36} y={-0.36} width={0.72} height={0.72} rx={0.08} />
            <line x1={0} y1={0} x2={0.52} y2={0} />
          </g>
        )}

        {/* Estimated robot pose + 3-sigma covariance ellipse */}
        {pose?.valid && (
          <g>
            <ellipse
              cx={sx(pose.x_m)}
              cy={sy(pose.y_m)}
              rx={Math.max(0.12, Math.min(1.5, pose.x_std_m * 3))}
              ry={Math.max(0.12, Math.min(1.5, pose.y_std_m * 3))}
              className="field-cov"
            />
            <g
              transform={`translate(${sx(pose.x_m)} ${sy(pose.y_m)}) rotate(${
                (-pose.yaw_rad * 180) / Math.PI
              })`}
              className="field-robot"
            >
              <rect x={-0.38} y={-0.38} width={0.76} height={0.76} rx={0.09} />
              <polygon points="0.44,0 0.12,-0.18 0.12,0.18" className="field-robot-arrow" />
            </g>
          </g>
        )}
      </svg>

      {pose && (
        <dl className="pose-readout">
          <div>
            <dt>X</dt>
            <dd>{pose.valid ? `${pose.x_m.toFixed(3)} m` : '—'}</dd>
          </div>
          <div>
            <dt>Y</dt>
            <dd>{pose.valid ? `${pose.y_m.toFixed(3)} m` : '—'}</dd>
          </div>
          <div>
            <dt>Yaw</dt>
            <dd>
              {pose.valid
                ? `${((pose.yaw_rad * 180) / Math.PI).toFixed(1)}°`
                : '—'}
            </dd>
          </div>
          <div>
            <dt>&sigma;x / &sigma;y</dt>
            <dd>
              {pose.valid
                ? `${(pose.x_std_m * 100).toFixed(1)} / ${(pose.y_std_m * 100).toFixed(1)} cm`
                : '—'}
            </dd>
          </div>
          <div>
            <dt>RMS</dt>
            <dd>{pose.valid ? `${pose.reproj_rms_px.toFixed(3)} px` : '—'}</dd>
          </div>
          <div>
            <dt>Tags</dt>
            <dd>
              {pose.tag_count}
              {pose.rejected_tag_count > 0 ? ` (${pose.rejected_tag_count} rej)` : ''}
            </dd>
          </div>
        </dl>
      )}
    </section>
  );
}
