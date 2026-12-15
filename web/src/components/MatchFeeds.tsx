import type {VisionStore} from '../store/visionStore';
import type {AppSnapshot} from '../types';
import {
  getCameraFeedback,
  getCameraStatusDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {CameraThumbnail} from './CameraThumbnail';
import {sourceMode} from './telemetryStatus';

export function MatchFeeds({snapshot, store}: {snapshot: AppSnapshot; store: VisionStore}) {
  const cameras = snapshot.cameras.filter((cam) => !cam.persisted_offline && cam.enabled);
  const source = sourceMode(snapshot, store.getUiState().transportMode);
  return (
    <aside className="match-feeds" aria-label="Match camera feeds">
      {!cameras.length && <p className="alert-banner alert-banner-fault" role="alert">No active cameras</p>}
      {cameras.map((cam) => {
        const ageMs = store.computedFrameAgeMs(cam.stable_key);
        const status = getCameraStatusDisplay(cam, ageMs);
        const {alerts, poseTrust} = getCameraFeedback(cam, ageMs, snapshot.field.name);
        return (
          <article key={cam.stable_key} className="match-feed">
            <div className="row-between">
              <h3 className="panel-heading">{cam.name}</h3>
              {status.severity !== 'ok' ? (
                <StatusBadge severity={status.severity} label={status.label} />
              ) : (
                <span className="mono">{cam.actual_fps.toFixed(1)} fps · {cam.visible_tag_count} tags</span>
              )}
            </div>
            <div className="match-preview">
              <CameraThumbnail camera={cam} store={store} />
            </div>
            <div className="row-between">
              <span>{cam.stream.enabled ? source : 'Stream paused'}</span>
              <StatusBadge {...poseTrust} />
            </div>
            {alerts.map((alert) => (
              <div key={alert.id} className={`alert-banner alert-banner-${alert.severity}`} role="alert">
                {alert.title}
              </div>
            ))}
          </article>
        );
      })}
    </aside>
  );
}
