import {memo, useId} from 'react';
import {HIGH_AMBIGUITY_RATIO_THRESHOLD, type CameraState} from '../types';
import {StatusBadge} from './CameraFaultBanners';
import {useStabilizedTags} from './uiStability';

interface TagsTableProps {
  camera: CameraState;
  selectedTagId: number | null;
  onSelectTag: (tagId: number | null) => void;
}

export const TagsTable = memo(function TagsTable({
  camera,
  selectedTagId,
  onSelectTag,
}: TagsTableProps) {
  const captionId = useId();
  const result = camera.latest_result;
  const tags = result?.tags ?? [];
  const unknownSet = new Set(result?.unknown_tag_ids ?? []);
  const rows = useStabilizedTags(tags, camera.stable_key);

  return (
    <section className="panel panel-tight tags-table-panel" aria-labelledby={captionId}>
      <div className="row-between tags-table-header">
        <h3 id={captionId} className="panel-heading tags-table-heading">
          <span>Live Detected AprilTags</span>
          <span className="badge badge-neutral tags-count-slot">{tags.length}</span>
        </h3>
        <span className="field-hint">
          Click a row to highlight that tag on the camera canvas.
        </span>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-label={`Scrollable tag detections for ${camera.name}`}
        className="table-wrapper tags-table-wrapper"
      >
        <table className="data-table data-table-responsive tags-table">
          <caption className="visually-hidden">
            Live AprilTag detections for camera {camera.name}
          </caption>
          <thead>
            <tr>
              <th scope="col" className="col-tag-id">Tag ID</th>
              <th scope="col" className="col-dist-m">Distance (m)</th>
              <th scope="col" className="col-ambiguity">Ambiguity</th>
              <th scope="col" className="col-reproj-px">Reproj Error (px)</th>
              <th scope="col" className="col-margin">Decision Margin</th>
              <th scope="col" className="col-trust">Trust / Status</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="text-muted">
                  No AprilTags currently detected in {camera.name}.
                </td>
              </tr>
            ) : (
              rows.map(({key, tag, isHeld}) => {
                const isUnknown = tag.in_layout === false || unknownSet.has(tag.tag_id);
                const highAmb =
                  !isUnknown &&
                  (tag.reject_reason === 'ambiguity' ||
                    tag.ambiguity > HIGH_AMBIGUITY_RATIO_THRESHOLD);
                const isSelected = selectedTagId === tag.tag_id;
                const rowClass = isHeld
                  ? isSelected
                    ? 'row-active row-held'
                    : 'row-held'
                  : isSelected
                    ? 'row-active'
                    : isUnknown || (!tag.valid && !highAmb)
                      ? 'row-fault'
                      : highAmb
                        ? 'row-warn'
                        : undefined;

                let trustSev: 'ok' | 'warn' | 'fault' | 'neutral' = 'ok';
                let trustText = result?.is_single_tag ? 'Single-Tag' : 'Multi-Tag';
                if (isHeld) {
                  trustSev = 'neutral';
                  trustText = 'Recent';
                } else if (!camera.calibrated_for_resolution) {
                  trustSev = 'fault';
                  trustText = 'Uncalibrated';
                } else if (isUnknown) {
                  trustSev = 'fault';
                  trustText = 'NOT IN LAYOUT';
                } else if (highAmb) {
                  trustSev = 'warn';
                  trustText = 'High Ambiguity';
                } else if (!tag.valid) {
                  trustSev = 'fault';
                  trustText = `Rejected (${tag.reject_reason || 'invalid'})`;
                } else if (result?.is_single_tag) {
                  trustSev = 'warn';
                  trustText = 'Single-Tag Low Trust';
                }

                return (
                  <tr
                    key={key}
                    className={rowClass}
                    onClick={() =>
                      onSelectTag(isSelected ? null : tag.tag_id)
                    }
                  >
                    <th scope="row" className="col-tag-id">
                      <button
                        type="button"
                        className="btn btn-compact"
                        aria-pressed={isSelected}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          onSelectTag(isSelected ? null : tag.tag_id);
                        }}
                      >
                        #{tag.tag_id}
                      </button>
                    </th>
                    <td data-label="Distance" className="mono col-dist-m">
                      {Number.isFinite(tag.range_m) && tag.range_m > 0
                        ? `${tag.range_m.toFixed(2)} m`
                        : '—'}
                    </td>
                    <td data-label="Ambiguity" className="mono col-ambiguity">
                      {Number.isFinite(tag.ambiguity)
                        ? tag.ambiguity.toFixed(3)
                        : '—'}
                    </td>
                    <td data-label="Reproj Error" className="mono col-reproj-px">
                      {Number.isFinite(tag.reprojection_error_px)
                        ? `${tag.reprojection_error_px.toFixed(2)} px`
                        : '—'}
                    </td>
                    <td data-label="Decision Margin" className="mono col-margin">
                      {Number.isFinite(tag.decision_margin)
                        ? tag.decision_margin.toFixed(1)
                        : '—'}
                    </td>
                    <td data-label="Trust" className="col-trust">
                      <StatusBadge severity={trustSev} label={trustText} />
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
});
