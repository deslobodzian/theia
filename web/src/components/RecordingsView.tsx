import {memo, useEffect, useId, useState} from 'react';
import type {
  AppSnapshot,
  FmsState,
  MatchListResponse,
  MatchManifest,
  MatchOverlayFrame,
  MatchOverlaysResponse,
  MatchRecordingConfigPatch,
  MatchRecordingStatus,
  MatchStartStopResponse,
  MatchTelemetryResponse,
  MatchTelemetrySample,
  RecordedEntry,
  RecordingSummary,
} from '../types';
import {StatusBadge} from './CameraFaultBanners';
import {IconArchive, IconDownload, IconPlay, IconRefresh, IconTrash} from './Icons';
import {MatchPlaybackView} from './MatchPlaybackView';

export type RecordingsMode = 'matches' | 'snapshots';

interface RecordingsViewProps {
  refreshTrigger: number;
  recordingSummary: RecordingSummary;
  disabled: boolean;
  listRecordings: () => Promise<RecordedEntry[] | null>;
  onDeleteRecording: (filename: string) => Promise<boolean>;
  getDownloadUrl: (imageUrlOrFilename: string) => string;
  getLastError?: () => string | null;
  initialMode?: RecordingsMode;
  fms?: FmsState;
  matchRecording?: MatchRecordingStatus;
  initialMatches?: MatchManifest[];
  initialTelemetryByMatchId?: Record<string, MatchTelemetrySample[]>;
  initialOverlaysByMatchId?: Record<string, Record<string, MatchOverlayFrame[]>>;
  listMatches?: () => Promise<MatchListResponse | null>;
  getMatchTelemetry?: (matchId: string) => Promise<MatchTelemetryResponse | null>;
  getMatchOverlays?: (matchId: string) => Promise<MatchOverlaysResponse | null>;
  startMatchRecording?: (label?: string) => Promise<MatchStartStopResponse | null>;
  stopMatchRecording?: () => Promise<MatchStartStopResponse | null>;
  updateMatchRecordingConfig?: (
    patch: MatchRecordingConfigPatch,
  ) => Promise<AppSnapshot | null>;
  deleteMatch?: (matchId: string) => Promise<boolean>;
  getMatchVideoUrl?: (matchIdOrUrl: string, filename?: string) => string;
}

/**
 * Extracts the download filename (with extension) from a recording's image_url
 * (e.g. "/api/recordings/00001_cam0_snap.bmp" -> "00001_cam0_snap.bmp"), falling
 * back to entry.id only when image_url has no path basename.
 */
export function extractRecordingDownloadFilename(
  imageUrl: string,
  fallbackId: string,
): string {
  const withoutQuery = imageUrl.split(/[?#]/, 1)[0] ?? '';
  const segment = withoutQuery.split('/').filter(Boolean).pop() ?? '';
  if (segment) {
    try {
      return decodeURIComponent(segment);
    } catch {
      return segment;
    }
  }
  return fallbackId;
}

const BYTES_PER_KB = 1024;
const BYTES_PER_MB = 1024 * BYTES_PER_KB;
const BYTES_PER_GB = 1024 * BYTES_PER_MB;
const MIN_RECORDING_MAX_BYTES = BYTES_PER_MB;
const DEFAULT_RECORDING_MAX_BYTES = 512 * BYTES_PER_MB;
const DISK_USAGE_WARN_PCT = 75;
const DISK_USAGE_FAULT_PCT = 90;

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB';
  if (bytes >= BYTES_PER_GB) {
    return `${(bytes / BYTES_PER_GB).toFixed(2)} GB`;
  }
  if (bytes >= BYTES_PER_MB) {
    return `${(bytes / BYTES_PER_MB).toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / BYTES_PER_KB))} KB`;
}

const NOOP_LIST_MATCHES = async (): Promise<MatchListResponse | null> => ({
  matches: [],
  disk_used_bytes: 0,
  max_disk_bytes: 0,
  active_match_id: '',
});
const NOOP_GET_TELEMETRY = async (
  matchId: string,
): Promise<MatchTelemetryResponse | null> => ({match_id: matchId, samples: []});
const NOOP_GET_OVERLAYS = async (
  matchId: string,
): Promise<MatchOverlaysResponse | null> => ({match_id: matchId, cameras: {}});
const NOOP_START_STOP = async (): Promise<MatchStartStopResponse | null> => null;
const NOOP_UPDATE_CONFIG = async (): Promise<AppSnapshot | null> => null;
const NOOP_DELETE_MATCH = async (): Promise<boolean> => false;
const NOOP_VIDEO_URL = (idOrUrl: string): string => idOrUrl;

export const RecordingsView = memo(function RecordingsView({
  refreshTrigger,
  recordingSummary,
  disabled,
  listRecordings,
  onDeleteRecording,
  getDownloadUrl,
  getLastError,
  initialMode = 'matches',
  fms,
  matchRecording,
  initialMatches,
  initialTelemetryByMatchId,
  initialOverlaysByMatchId,
  listMatches,
  getMatchTelemetry,
  getMatchOverlays,
  startMatchRecording,
  stopMatchRecording,
  updateMatchRecordingConfig,
  deleteMatch,
  getMatchVideoUrl,
}: RecordingsViewProps) {
  const headingId = useId();
  const [mode, setMode] = useState<RecordingsMode>(initialMode);
  const [entries, setEntries] = useState<RecordedEntry[]>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadList() {
    setLoading(true);
    setError(null);
    try {
      const data = await listRecordings();
      if (data === null) {
        setError(getLastError?.() || 'Failed to load recordings from vision server.');
        return;
      }
      const rev = [...data].reverse();
      setEntries(rev);
      setSelectedIdx((prev) => Math.min(prev, Math.max(0, rev.length - 1)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load recordings');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadList();
  }, [refreshTrigger]);

  const current = entries[selectedIdx] ?? null;
  const meta = current?.metadata ?? {};

  const bytesUsed = recordingSummary.bytes_written ?? 0;
  const maxBytes = Math.max(
    MIN_RECORDING_MAX_BYTES,
    recordingSummary.max_bytes ?? DEFAULT_RECORDING_MAX_BYTES,
  );
  const diskPct = Math.min(100, (bytesUsed / maxBytes) * 100);
  const diskSev =
    diskPct >= DISK_USAGE_FAULT_PCT
      ? 'fault'
      : diskPct >= DISK_USAGE_WARN_PCT
        ? 'warn'
        : 'ok';
  const dirPath = recordingSummary.dir || recordingSummary.output_dir || '~/.config/frc-vision/recordings';

  function handleDownloadMetadata(entry: RecordedEntry) {
    const blob = new Blob([JSON.stringify(entry.metadata ?? {}, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${entry.id.replace(/\.[^.]+$/, '')}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleDeleteCurrent() {
    if (!current || disabled || deleting) return;
    setDeleting(true);
    setError(null);
    try {
      const ok = await onDeleteRecording(current.id);
      if (ok) {
        await loadList();
      } else {
        setError(getLastError?.() || 'Failed to delete recording.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete recording');
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className="stack-md">
      {/* Zero-shift top mode switcher between Match Videos and Frame Snapshots */}
      <div className="recordings-mode-bar">
        <div
          className="tablist recordings-mode-tabs"
          role="tablist"
          aria-label="Recordings view mode"
        >
          <button
            type="button"
            role="tab"
            id="rec-tab-matches"
            className="tab-btn"
            aria-selected={mode === 'matches'}
            aria-controls="rec-panel-matches"
            onClick={() => setMode('matches')}
          >
            <IconPlay size={14} />
            <span className="recordings-tab-label">
              Match Videos ({matchRecording?.match_count ?? initialMatches?.length ?? 0})
            </span>
            {matchRecording?.active && (
              <span className="match-rec-pulse-dot" aria-label="Recording active" />
            )}
          </button>
          <button
            type="button"
            role="tab"
            id="rec-tab-snapshots"
            className="tab-btn"
            aria-selected={mode === 'snapshots'}
            aria-controls="rec-panel-snapshots"
            onClick={() => setMode('snapshots')}
          >
            <IconArchive size={14} />
            <span className="recordings-tab-label">
              Frame Snapshots ({recordingSummary.frames_written ?? entries.length})
            </span>
          </button>
        </div>
      </div>

      {mode === 'matches' ? (
        <div id="rec-panel-matches" role="tabpanel" aria-labelledby="rec-tab-matches">
          <MatchPlaybackView
            fms={fms}
            matchRecording={matchRecording}
            disabled={disabled}
            initialMatches={initialMatches}
            initialTelemetryByMatchId={initialTelemetryByMatchId}
            initialOverlaysByMatchId={initialOverlaysByMatchId}
            listMatches={listMatches ?? NOOP_LIST_MATCHES}
            getMatchTelemetry={getMatchTelemetry ?? NOOP_GET_TELEMETRY}
            getMatchOverlays={getMatchOverlays ?? NOOP_GET_OVERLAYS}
            startMatchRecording={startMatchRecording ?? NOOP_START_STOP}
            stopMatchRecording={stopMatchRecording ?? NOOP_START_STOP}
            updateMatchRecordingConfig={
              updateMatchRecordingConfig ?? NOOP_UPDATE_CONFIG
            }
            deleteMatch={deleteMatch ?? NOOP_DELETE_MATCH}
            getMatchVideoUrl={getMatchVideoUrl ?? NOOP_VIDEO_URL}
            getLastError={getLastError}
          />
        </div>
      ) : (
        <section
          id="rec-panel-snapshots"
          role="tabpanel"
          aria-labelledby="rec-tab-snapshots"
          className="panel"
        >
      <div className="panel-header">
        <div className="stack-sm">
          <div className="row-wrap">
            <IconArchive size={18} />
            <h2 id={headingId} className="panel-heading">
              Recorded Frame Snapshots
            </h2>
            <span className="badge badge-neutral">
              {entries.length} {entries.length === 1 ? 'snapshot' : 'snapshots'}
            </span>
          </div>
          <span className="field-hint mono">Directory: {dirPath}</span>
        </div>

        <div className="row-wrap" style={{gap: '12px'}}>
          {/* Disk Budget Meter */}
          <div className="stack-sm" style={{minInlineSize: 'min(220px, 100%)'}}>
            <div className="row-between">
              <span className="kpi-focal-label">Disk Budget</span>
              <StatusBadge
                severity={diskSev}
                label={`${formatBytes(bytesUsed)} / ${formatBytes(maxBytes)}`}
              />
            </div>
            <div
              className="meter-track"
              role="meter"
              aria-label="Recordings disk budget usage"
              aria-valuemin={0}
              aria-valuemax={maxBytes}
              aria-valuenow={bytesUsed}
            >
              <div
                className={`meter-fill ${
                  diskSev === 'fault'
                    ? 'meter-fill-fault'
                    : diskSev === 'warn'
                      ? 'meter-fill-warn'
                      : ''
                }`}
                style={{
                  inlineSize: `${bytesUsed > 0 ? Math.max(2, diskPct).toFixed(1) : '0.0'}%`,
                }}
              />
            </div>
          </div>

          <button
            type="button"
            className="btn"
            disabled={loading}
            onClick={() => void loadList()}
          >
            <IconRefresh size={15} />
            <span>{loading ? 'Refreshing…' : 'Refresh Archive'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <div className="alert-body">
            <span className="alert-title">Recordings error</span>
            <p className="alert-detail">{error}</p>
          </div>
        </div>
      )}

      {!loading && !error && entries.length === 0 ? (
        <div className="empty-state">
          <IconArchive size={28} />
          <p>
            <strong>No saved snapshots yet.</strong>
          </p>
          <p>
            Open any camera in the Camera view and click <strong>Capture Snapshot</strong> to inspect frames and JSON sidecar metadata here.
          </p>
        </div>
      ) : entries.length > 0 ? (
        <div className="recordings-grid">
          <ul className="rec-list" aria-label="Recorded snapshots">
            {entries.map((entry, idx) => (
              <li key={entry.id}>
                <button
                  type="button"
                  className={`rec-item ${idx === selectedIdx ? 'rec-item-active' : ''}`}
                  aria-current={idx === selectedIdx ? 'true' : undefined}
                  onClick={() => setSelectedIdx(idx)}
                >
                  <span className="mono" style={{fontWeight: 700}}>
                    {entry.id}
                  </span>
                  <span className="field-hint mono">
                    {String(entry.metadata.camera_name ?? entry.metadata.backend ?? 'vision')} ·{' '}
                    {Array.isArray(entry.metadata.detections)
                      ? `${entry.metadata.detections.length} tags`
                      : 'snapshot'}
                  </span>
                </button>
              </li>
            ))}
          </ul>

          {current && (() => {
            const resolvedImageHref = current.image_url
              ? getDownloadUrl(current.image_url) || current.image_url
              : '';
            const downloadFilename = current.image_url
              ? extractRecordingDownloadFilename(current.image_url, current.id)
              : current.id;
            return (
              <div className="stack-md">
                <div className="row-between">
                  <span className="mono" style={{fontWeight: 700}}>
                    {current.id}
                  </span>
                  <div className="row-wrap">
                    {current.image_url ? (
                      <a
                        className="btn btn-compact"
                        href={resolvedImageHref}
                        download={downloadFilename}
                      >
                        <IconDownload size={15} />
                        <span>Download Frame</span>
                      </a>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-compact"
                        onClick={() => handleDownloadMetadata(current)}
                      >
                        <IconDownload size={15} />
                        <span>Download JSON</span>
                      </button>
                    )}

                    <button
                      type="button"
                      className="btn btn-danger btn-compact"
                      disabled={disabled || deleting}
                      onClick={() => void handleDeleteCurrent()}
                    >
                      <IconTrash size={15} />
                      <span>{deleting ? 'Deleting…' : 'Delete Snapshot'}</span>
                    </button>
                  </div>
                </div>

                {current.image_url ? (
                  <div className="viewport-frame">
                    <img
                      src={resolvedImageHref}
                      alt={`Recorded frame ${current.id}`}
                      className="viewport-canvas"
                      style={{objectFit: 'contain'}}
                    />
                  </div>
                ) : (
                  <div className="empty-state">
                    <p>Snapshot captured in Replay mode (metadata preview below).</p>
                  </div>
                )}

                <div className="grid-2 recordings-meta-grid">
                  <div className="stack-sm">
                    <h3 className="section-subheading">Detector Metadata</h3>
                    <pre className="code-snippet">
                      {JSON.stringify(meta.detector ?? meta, null, 2)}
                    </pre>
                  </div>
                  <div className="stack-sm">
                    <h3 className="section-subheading">Camera &amp; Pose Metadata</h3>
                    <pre className="code-snippet">
                      {JSON.stringify(meta.intrinsics ?? meta.pose ?? {}, null, 2)}
                    </pre>
                  </div>
                </div>
              </div>
            );
          })()}
        </div>
      ) : null}
        </section>
      )}
    </div>
  );
});
