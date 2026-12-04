import type {GenericDetection, TagDetection} from '../types';

interface Props {
  tags: TagDetection[];
  objects: GenericDetection[];
  selectedTagId: number | null;
  onSelectTag: (id: number | null) => void;
}

export function DetectionsTable({
  tags,
  objects,
  selectedTagId,
  onSelectTag,
}: Props) {
  return (
    <section className="panel table-panel" aria-labelledby="detections-heading">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 id="detections-heading">Detections Inspector</h2>
          <span className="meta-pill">
            {tags.length} AprilTags &middot; {objects.length} Objects
          </span>
        </div>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby="tags-table-caption"
        className="table-wrapper"
      >
        <table className="det-table">
          <caption id="tags-table-caption" className="visually-hidden">
            Detected AprilTags with pose range, reprojection RMS, margin, Hamming distance, and ambiguity
          </caption>
          <thead>
            <tr>
              <th scope="col">Tag</th>
              <th scope="col">Status</th>
              <th scope="col">Range</th>
              <th scope="col">Reproj RMS</th>
              <th scope="col">Margin</th>
              <th scope="col">Hamming</th>
              <th scope="col">Ambiguity</th>
            </tr>
          </thead>
          <tbody>
            {tags.length === 0 ? (
              <tr>
                <td colSpan={7} className="empty-cell">
                  No AprilTags detected in current frame.
                </td>
              </tr>
            ) : (
              tags.map((t, i) => {
                const selected = selectedTagId === t.tag_id;
                return (
                  <tr
                    key={`${t.tag_id}-${i}`}
                    className={selected ? 'row-selected' : undefined}
                    onClick={() => onSelectTag(selected ? null : t.tag_id)}
                  >
                    <th scope="row">
                      <button
                        type="button"
                        className="row-btn"
                        aria-pressed={selected}
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectTag(selected ? null : t.tag_id);
                        }}
                      >
                        #{t.tag_id}
                      </button>
                    </th>
                    <td>
                      <span
                        className={
                          t.valid ? 'status-chip status-ok' : 'status-chip status-bad'
                        }
                      >
                        {t.valid ? 'Valid' : t.reject_reason ?? 'Rejected'}
                      </span>
                    </td>
                    <td>{t.range_m > 0 ? `${t.range_m.toFixed(2)} m` : '—'}</td>
                    <td>{t.reprojection_error_px.toFixed(3)} px</td>
                    <td>{t.decision_margin.toFixed(1)}</td>
                    <td>{t.hamming}</td>
                    <td>{t.ambiguity.toFixed(3)}</td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {objects.length > 0 && (
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="objects-table-caption"
          className="table-wrapper objects-wrapper"
        >
          <table className="det-table obj-table">
            <caption id="objects-table-caption" className="visually-hidden">
              Detected non-tag 2D objects from registered custom detectors
            </caption>
            <thead>
              <tr>
                <th scope="col">Object</th>
                <th scope="col">Confidence</th>
                <th scope="col">BBox (x, y, w, h)</th>
                <th scope="col">Metrics</th>
              </tr>
            </thead>
            <tbody>
              {objects.map((o, idx) => (
                <tr key={`o-${o.id}-${idx}`}>
                  <th scope="row">{o.label}</th>
                  <td>{(o.confidence * 100).toFixed(1)}%</td>
                  <td>
                    {o.bbox_px.map((v) => Math.round(v)).join(', ')} px
                  </td>
                  <td>
                    {Object.entries(o.metrics)
                      .map(([k, v]) => `${k}: ${v.toFixed(1)}`)
                      .join(' · ') || '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
