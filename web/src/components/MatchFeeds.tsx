import type {VisionStore} from '../store/visionStore';
import type {AppSnapshot, CameraState} from '../types';
import {
  getCameraFeedback,
  getCameraStatusDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {CameraThumbnail} from './CameraThumbnail';
import {sourceMode} from './telemetryStatus';
import {useStabilizedAlerts} from './uiStability';

function MatchFeedCard({
  cam,
  fieldName,
  source,
  store,
}: {
  cam: CameraState;
  fieldName: string;
  source: ReturnType<typeof sourceMode>;
  store: VisionStore;
}) {
  const ageMs = store.computedFrameAgeMs(cam.stable_key);
  const staleThresholdMs = store.staleThresholdMsForCamera(cam.stable_key);
  const status = getCameraStatusDisplay(cam, ageMs, staleThresholdMs);
  const {alerts, poseTrust} = getCameraFeedback(cam, ageMs, fieldName, staleThresholdMs);
  const visibleAlerts = useStabilizedAlerts(alerts, cam.stable_key);

  return (
    <article className="match-feed">
      <div className="row-between">
        <h3 className="panel-heading">{cam.name}</h3>
        {status.severity !== 'ok' ? (
          <StatusBadge severity={status.severity} label={status.label} />
        ) : (
          <span className="mono match-feed-fps">
            {cam.actual_fps.toFixed(1)} fps · {cam.visible_tag_count}{' '}
            {cam.visible_tag_count === 1 ? 'tag' : 'tags'}
          </span>
        )}
      </div>
      <div className="match-preview">
        <CameraThumbnail camera={cam} store={store} />
        {visibleAlerts.length > 0 && (
          <div className="viewport-alert-overlay match-preview-alert-overlay">
            <div className="alert-stack" role="alert" aria-live="polite">
              {visibleAlerts.map((alert) => (
                <div
                  key={alert.id}
                  className={`alert-banner alert-banner-${alert.severity}`}
                >
                  {alert.title}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
      <div className="row-between">
        <span>{cam.stream.enabled ? source : 'Stream paused'}</span>
        <StatusBadge {...poseTrust} />
      </div>
    </article>
  );
}

export function MatchFeeds({snapshot, store}: {snapshot: AppSnapshot; store: VisionStore}) {
  const cameras = snapshot.cameras.filter((cam) => !cam.persisted_offline && cam.enabled);
  const source = sourceMode(snapshot, store.getUiState().transportMode);
  return (
    <aside className="match-feeds" aria-label="Match camera feeds">
      {!cameras.length && <p className="alert-banner alert-banner-fault" role="alert">No active cameras</p>}
      {cameras.map((cam) => (
        <MatchFeedCard
          key={cam.stable_key}
          cam={cam}
          fieldName={snapshot.field.name}
          source={source}
          store={store}
        />
      ))}
    </aside>
  );
}
