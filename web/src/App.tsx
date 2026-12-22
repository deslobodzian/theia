import {useCallback, useEffect, useState} from 'react';
import {CameraTuningView} from './components/CameraTuningView';
import {FieldFusionView} from './components/FieldFusionView';
import {IconXOctagon} from './components/Icons';
import {
  CopySettingsDialog,
  DeleteCameraDialog,
  ImportConfigDialog,
} from './components/Modals';
import {OverviewGrid} from './components/OverviewGrid';
import {RecordingsView} from './components/RecordingsView';
import {SetupTestingView} from './components/SetupTestingView';
import {
  TrustSafetyHeader,
  type ActivePage,
  type MatchLockAttemptResult,
} from './components/TrustSafetyHeader';
import {
  DEFAULT_OVERLAY_OPTIONS,
  useVisionSnapshot,
  useVisionStore,
} from './store/visionStore';
import type {
  CalibrationImportFormat,
  CalibrationIoFormat,
  CalibrationStartRequest,
  CameraConfigPatch,
  CameraState,
  CopyFromCameraRequest,
  FaultScenarioId,
  FieldLayoutRequest,
  FmsStreamPolicy,
  FusionConfigPatch,
  MatchRecordingConfigPatch,
  Nt4ConfigPatch,
  OverlayOptions,
  StreamViewMode,
  TalosConfigPatch,
  TransportMode,
} from './types';

const HTTP_STATUS_FORBIDDEN = 403;

function streamView(page: ActivePage): StreamViewMode {
  if (page === 'field' || page === 'match') return page;
  return page === 'camera' ? 'detail' : 'overview';
}

export function parsePageFromSearch(search: string): ActivePage {
  try {
    const v = new URLSearchParams(search).get('view');
    if (
      v === 'overview' ||
      v === 'camera' ||
      v === 'field' ||
      v === 'match' ||
      v === 'recordings' ||
      v === 'setup'
    ) {
      return v;
    }
  } catch {
    // ignore
  }
  return 'overview';
}

export function initialPageFromUrl(): ActivePage {
  if (typeof window === 'undefined') return 'overview';
  return parsePageFromSearch(window.location.search);
}

/** Current URL with `view` set, preserving other parameters and the hash. */
export function buildPageUrl(href: string, page: ActivePage): string {
  const url = new URL(href);
  url.searchParams.set('view', page);
  return `${url.pathname}${url.search}${url.hash}`;
}

export function formatDocumentTitle(
  activePage: ActivePage,
  selectedCameraName: string | null,
): string {
  const labels: Record<ActivePage, string> = {
    overview: 'Overview',
    camera: selectedCameraName ? `Camera ${selectedCameraName}` : 'Camera Tuning',
    field: 'Field & Fusion',
    match: 'Match View',
    recordings: 'Recordings',
    setup: 'Setup & Testing',
  };
  return `${labels[activePage]} | Theia`;
}

export function buildConfigExportFilename(date = new Date()): string {
  return `theia-vision-config-${date.toISOString().slice(0, 10)}.json`;
}

export interface ConnectingStateProps {
  serverHost: string;
  lastError: string | null;
  lastErrorStatus: number | null;
  onLaunchReplay: () => void;
  onRetryLive: () => void;
}

export function ConnectingState({
  serverHost,
  lastError,
  lastErrorStatus,
  onLaunchReplay,
  onRetryLive,
}: ConnectingStateProps) {
  const errorHeading =
    lastErrorStatus === HTTP_STATUS_FORBIDDEN
      ? 'HTTP 403 — Request Rejected'
      : lastErrorStatus !== null && lastErrorStatus > 0
        ? `HTTP ${lastErrorStatus} Error`
        : 'Connection Error';

  return (
    <section className="empty-state connecting-state" aria-live="polite">
      <h2 className="panel-heading">Connecting to Theia Vision Engine…</h2>
      <p>
        Waiting for telemetry from the Mac mini vision server
        {serverHost ? ` (${serverHost})` : ''}. You can also test the full multi-camera dashboard standalone without a robot.
      </p>
      <div className="row-wrap">
        <button
          type="button"
          className="btn btn-primary"
          onClick={onLaunchReplay}
        >
          Launch Recorded Replay Mode
        </button>
        <button
          type="button"
          className="btn"
          onClick={onRetryLive}
        >
          Retry Live Server
        </button>
      </div>
      {/* Keep diagnostic slot below controls with reserved height so buttons never shift when an initial HTTP error arrives. */}
      <div className="connecting-error-slot">
        {lastError && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconXOctagon size={16} />
            </span>
            <div className="alert-body">
              <span className="alert-title">{errorHeading}</span>
              <p className="alert-detail">{lastError}</p>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

export function App() {
  const store = useVisionStore();
  const ui = useVisionSnapshot();

  const [activePage, setActivePage] = useState<ActivePage>(() => initialPageFromUrl());
  const [selectedTagId, setSelectedTagId] = useState<number | null>(null);
  const [copyDialogOpen, setCopyDialogOpen] = useState(false);
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [deleteTargetCamera, setDeleteTargetCamera] = useState<CameraState | null>(null);
  const [saving, setSaving] = useState(false);
  const [recVersion, setRecVersion] = useState(0);
  const [announcement, setAnnouncement] = useState('');
  const [overlays, setOverlays] = useState<OverlayOptions>(() => ({
    ...DEFAULT_OVERLAY_OPTIONS,
  }));

  // Start transport once on mount
  useEffect(() => {
    store.start();
    return () => store.stop();
  }, [store]);

  const snapshot = ui.snapshot;
  const selectedCamera =
    snapshot?.cameras.find((c) => c.stable_key === ui.selectedCameraKey) ??
    snapshot?.cameras[0] ??
    null;

  // Keep bandwidth-aware WebSocket stream selection in sync with active page & camera
  useEffect(() => {
    store.setStreamSelection(selectedCamera?.stable_key ?? null, streamView(activePage));
  }, [store, activePage, selectedCamera?.stable_key]);

  // Update SPA document title on view switch (WCAG 2.4.2)
  useEffect(() => {
    document.title = formatDocumentTitle(activePage, selectedCamera?.name ?? null);
  }, [activePage, selectedCamera?.name]);

  // Keep the page in the URL so refresh, bookmarks, and Back/Forward work.
  useEffect(() => {
    if (initialPageFromUrl() !== activePage) {
      window.history.pushState(null, '', buildPageUrl(window.location.href, activePage));
    }
  }, [activePage]);
  useEffect(() => {
    const onPopState = () => setActivePage(initialPageFromUrl());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const handleSelectPage = useCallback((page: ActivePage) => {
    setActivePage(page);
    if (page === 'recordings') {
      setRecVersion((v) => v + 1);
    }
  }, []);

  const handleOpenCamera = useCallback(
    (stableKey: string) => {
      setSelectedTagId(null);
      store.setStreamSelection(stableKey, 'detail');
      setActivePage('camera');
    },
    [store],
  );

  const handleSwitchCamera = useCallback(
    (stableKey: string) => {
      setSelectedTagId(null);
      store.setStreamSelection(stableKey, streamView(activePage));
    },
    [store, activePage],
  );

  const handleSwitchTransport = useCallback(
    (mode: TransportMode) => {
      store.setTransportMode(mode);
      setAnnouncement(
        mode === 'replay'
          ? 'Switched to Recorded Replay offline simulation mode.'
          : 'Switched to Live Mac mini server mode.',
      );
    },
    [store],
  );

  const handleToggleOverlay = useCallback((key: keyof OverlayOptions) => {
    setOverlays((prev) => ({...prev, [key]: !prev[key]}));
  }, []);

  const handleToggleMatchLock = useCallback(
    async (
      locked: boolean,
      opts?: {unlockToken?: string; confirm?: boolean},
    ): Promise<MatchLockAttemptResult> => {
      const next = await store.setMatchLock(locked, opts);
      if (next) {
        setAnnouncement(
          locked
            ? 'Match Lock enabled. All configuration edits are locked.'
            : 'Match Lock unlocked. Editing is enabled.',
        );
        return {ok: true};
      }
      const errState = store.getUiState();
      const tokenRequired =
        errState.lastErrorStatus === HTTP_STATUS_FORBIDDEN &&
        (errState.lastErrorCode === 'unlock_token_required' ||
          errState.lastErrorCode === 'invalid_unlock_token' ||
          Boolean(errState.lastError?.toLowerCase().includes('unlock token')));
      return {ok: false, tokenRequired};
    },
    [store],
  );

  const handleSaveConfig = useCallback(async () => {
    setSaving(true);
    try {
      const next = await store.saveConfig();
      if (next) {
        setAnnouncement('Saved vision configuration to Mac mini.');
      }
    } finally {
      setSaving(false);
    }
  }, [store]);

  const handleExportConfig = useCallback(async () => {
    const cfg = await store.exportConfig();
    if (!cfg) return;
    const blob = new Blob([JSON.stringify(cfg, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = buildConfigExportFilename();
    a.click();
    URL.revokeObjectURL(url);
    setAnnouncement('Exported configuration JSON file.');
  }, [store]);

  const handleImportConfig = useCallback(
    async (cfgObj: unknown) => {
      const res = await store.importConfig(cfgObj as Record<string, unknown>);
      if (!res) {
        throw new Error(store.getUiState().lastError || 'Import failed');
      }
      setAnnouncement('Imported vision configuration JSON.');
    },
    [store],
  );

  const handleTriggerFault = useCallback(
    async (scenario: FaultScenarioId) => {
      const targetKey = selectedCamera?.stable_key;
      const res = await store.triggerFaultScenario(scenario, targetKey);
      if (res) {
        setAnnouncement(
          scenario === 'none'
            ? 'Cleared fault scenario; returned to normal operation.'
            : `Activated fault scenario: ${scenario}.`,
        );
      }
    },
    [store, selectedCamera?.stable_key],
  );

  const handleUpdateCameraConfig = useCallback(
    async (stableKey: string, patch: CameraConfigPatch): Promise<boolean> => {
      const res = await store.updateCameraConfig(stableKey, patch);
      if (res) {
        setAnnouncement('Updated camera configuration.');
        return true;
      }
      return false;
    },
    [store],
  );

  const handleIdentifyCamera = useCallback(
    async (stableKey: string) => {
      const res = await store.identifyCamera(stableKey);
      if (res) {
        setAnnouncement('Triggered 5-second camera identify pulse.');
      }
    },
    [store],
  );

  const handleRescanCameras = useCallback(async () => {
    const res = await store.rescanCameras();
    if (res) {
      setAnnouncement(`Rescanned USB cameras (${res.cameras.length} total).`);
    }
  }, [store]);

  const handleDeleteCamera = useCallback(
    async (stableKey: string) => {
      const res = await store.deleteCamera(stableKey);
      if (!res) {
        throw new Error(
          store.getUiState().lastError || 'Failed to remove saved camera.',
        );
      }
      setAnnouncement('Removed offline saved camera.');
    },
    [store],
  );

  const handleClearOfflineCameras = useCallback(async () => {
    const res = await store.clearOfflineCameras();
    if (res) {
      setAnnouncement('Cleared all offline saved cameras.');
    }
  }, [store]);

  const handleRebindCamera = useCallback(
    async (
      sourceKey: string,
      targetStableKey: string,
      includeCalibrations: boolean,
    ) => {
      const res = await store.rebindCamera(
        sourceKey,
        targetStableKey,
        includeCalibrations,
      );
      if (res?.ok) {
        setAnnouncement(
          res.action === 'swapped'
            ? `Swapped ${res.source_camera_name || sourceKey} and ${res.target_camera_name || targetStableKey} across USB ports.`
            : `Moved saved camera ${res.camera_name || sourceKey} onto live USB bus ${res.target_stable_key}.`,
        );
      }
      return res;
    },
    [store],
  );

  const handleCopyCameraSettings = useCallback(
    async (req: CopyFromCameraRequest) => {
      if (!selectedCamera) return;
      const res = await store.copyCameraSettings(selectedCamera.stable_key, req);
      if (!res) {
        throw new Error(
          store.getUiState().lastError || 'Failed to copy camera settings.',
        );
      }
      setAnnouncement(`Copied settings into ${selectedCamera.name}.`);
    },
    [store, selectedCamera],
  );

  const handleCaptureSnapshot = useCallback(
    async (stableKey: string) => {
      const res = await store.captureSnapshot(stableKey);
      if (res) {
        setRecVersion((v) => v + 1);
        setAnnouncement('Captured frame snapshot.');
      }
    },
    [store],
  );

  const handleDeleteRecording = useCallback(
    async (filename: string) => {
      const ok = await store.deleteRecording(filename);
      if (ok) {
        setRecVersion((v) => v + 1);
        setAnnouncement(`Deleted recording ${filename}.`);
      }
      return ok;
    },
    [store],
  );

  const handleUpdateNt4 = useCallback(
    async (patch: Nt4ConfigPatch): Promise<boolean> => {
      const res = await store.updateNt4(patch);
      if (res) {
        setAnnouncement('Updated NetworkTables 4.1 settings.');
        return true;
      }
      return false;
    },
    [store],
  );

  const handleUpdateTalos = useCallback(
    async (patch: TalosConfigPatch): Promise<boolean> => {
      const res = await store.updateTalos(patch);
      if (res) {
        setAnnouncement(
          patch.use_imu_prior
            ? 'Enabled talOS IMU heading prior.'
            : 'Disabled talOS IMU heading prior.',
        );
        return true;
      }
      return false;
    },
    [store],
  );

  const handleUpdateFusion = useCallback(
    async (patch: FusionConfigPatch) => {
      const res = await store.updateFusion(patch);
      if (res) {
        setAnnouncement('Updated multi-camera disagreement thresholds.');
      }
    },
    [store],
  );

  const handleSetFmsStreamPolicy = useCallback(
    async (policy: FmsStreamPolicy) => {
      const res = await store.setFmsStreamPolicy(policy);
      if (res?.ok) {
        const label =
          res.fms_stream_policy === 'shed'
            ? 'Pause Video (0 fps)'
            : res.fms_stream_policy === 'normal'
              ? 'Full Stream'
              : 'Low-BW (4 fps · 320px)';
        setAnnouncement(`Updated FMS match video policy to ${label}.`);
      }
      return res;
    },
    [store],
  );

  const handleSetFieldLayout = useCallback(
    async (req: FieldLayoutRequest) => {
      const res = await store.setFieldLayout(req);
      if (res) {
        setAnnouncement(`Loaded field layout: ${res.field.name}.`);
      }
    },
    [store],
  );

  const listRecordings = useCallback(async () => {
    return store.listRecordings();
  }, [store]);

  const getRecordingDownloadUrl = useCallback(
    (imageUrlOrFilename: string) => store.recordingDownloadUrl(imageUrlOrFilename),
    [store],
  );

  const getLastError = useCallback(() => store.getUiState().lastError, [store]);
  const handleDismissError = useCallback(() => store.clearError(), [store]);
  const handleOpenCopyDialog = useCallback(() => setCopyDialogOpen(true), []);
  const handleCloseCopyDialog = useCallback(() => setCopyDialogOpen(false), []);
  const handleOpenImportDialog = useCallback(() => setImportDialogOpen(true), []);
  const handleCloseImportDialog = useCallback(() => setImportDialogOpen(false), []);
  const handleCloseDeleteDialog = useCallback(() => setDeleteTargetCamera(null), []);
  const handleOpenSetup = useCallback(() => handleSelectPage('setup'), [handleSelectPage]);

  const handleCalibrateStart = useCallback(
    async (k: string, opts?: CalibrationStartRequest) => {
      await store.calibrateStart(k, opts);
    },
    [store],
  );
  const handleCalibrateCapture = useCallback(
    async (k: string) => store.calibrateCapture(k),
    [store],
  );
  const handleCalibrateSolve = useCallback(
    async (k: string) => {
      await store.calibrateSolve(k);
    },
    [store],
  );
  const handleCalibrateCancel = useCallback(
    async (k: string) => {
      await store.calibrateCancel(k);
    },
    [store],
  );

  const handleDeleteCalibrationSample = useCallback(
    async (stableKey: string, sampleId: number) => {
      const res = await store.deleteCalibrationSample(stableKey, sampleId);
      if (res?.ok) {
        setAnnouncement(`Deleted calibration sample #${sampleId}.`);
      }
    },
    [store],
  );

  const handleExportCalibrationJson = useCallback(
    async (
      stableKey: string,
      format: CalibrationIoFormat,
      width?: number,
      height?: number,
    ) => {
      const doc = await store.exportCalibrationJson(stableKey, format, width, height);
      if (doc) {
        setAnnouncement(`Exported ${format} calibration JSON.`);
      }
      return doc;
    },
    [store],
  );

  const handleImportCalibrationJson = useCallback(
    async (
      stableKey: string,
      format: CalibrationImportFormat,
      data: unknown,
    ) => {
      const res = await store.importCalibrationJson(stableKey, format, data);
      if (res?.ok) {
        setAnnouncement(`Imported calibration for ${res.resolution}.`);
      }
      return res;
    },
    [store],
  );

  const handleRefreshModels = useCallback(async () => {
    const caps = await store.refreshModels();
    if (caps) {
      setAnnouncement(`Refreshed ML models (${caps.models.length} available).`);
    }
    return caps;
  }, [store]);

  const handleUploadModel = useCallback(
    async (file: File) => {
      const res = await store.uploadModel(file);
      if (res?.model) {
        setAnnouncement(`Uploaded ML model ${res.model.name}.`);
      }
      return res;
    },
    [store],
  );

  const handleSelectFieldMesh = useCallback(
    async (mesh: string) => {
      const res = await store.selectFieldMesh(mesh);
      if (res) {
        setAnnouncement(
          res.active_mesh
            ? `Selected 3D field model ${res.active_mesh}.`
            : 'Cleared active 3D field model (Off).',
        );
      }
      return res;
    },
    [store],
  );

  const handleUploadFieldMesh = useCallback(
    async (file: File) => {
      const res = await store.uploadFieldMesh(file, true);
      if (res?.mesh) {
        setAnnouncement(`Uploaded 3D field model ${res.mesh.name}.`);
      }
      return res;
    },
    [store],
  );

  const handleRefreshFieldMeshes = useCallback(async () => {
    const res = await store.refreshFieldMeshes();
    if (res) {
      setAnnouncement(`Refreshed 3D field models (${res.meshes.length} available).`);
    }
    return res;
  }, [store]);

  const handleDownloadCatalogAsset = useCallback(
    async (id: string) => {
      const res = await store.downloadCatalogAsset(id);
      if (res?.asset) {
        setAnnouncement(`Requested download for ${res.asset.display_name}.`);
      }
      return res;
    },
    [store],
  );

  const listMatches = useCallback(() => store.listMatches(), [store]);
  const getMatchTelemetry = useCallback(
    (matchId: string) => store.getMatchTelemetry(matchId),
    [store],
  );
  const getMatchOverlays = useCallback(
    (matchId: string) => store.getMatchOverlays(matchId),
    [store],
  );
  const handleStartMatchRecording = useCallback(
    async (label?: string) => {
      const res = await store.startMatchRecording(label);
      if (res?.ok) {
        setAnnouncement(
          `Started match recording ${res.match?.label || res.match_recording?.active_match_label || ''}.`,
        );
      }
      return res;
    },
    [store],
  );
  const handleStopMatchRecording = useCallback(async () => {
    const res = await store.stopMatchRecording();
    if (res?.ok) {
      setAnnouncement(`Stopped match recording ${res.match?.label || ''}.`);
    }
    return res;
  }, [store]);
  const handleUpdateMatchRecordingConfig = useCallback(
    async (patch: MatchRecordingConfigPatch) => {
      const snap = await store.updateMatchRecordingConfig(patch);
      if (snap) {
        setAnnouncement('Updated match video recorder settings.');
      }
      return snap;
    },
    [store],
  );
  const handleDeleteMatch = useCallback(
    async (matchId: string) => {
      const ok = await store.deleteMatch(matchId);
      if (ok) {
        setAnnouncement(`Deleted match recording ${matchId}.`);
      }
      return ok;
    },
    [store],
  );
  const getMatchVideoUrl = useCallback(
    (matchIdOrUrl: string, filename?: string) =>
      store.getMatchVideoUrl(matchIdOrUrl, filename),
    [store],
  );

  const isLocked = ui.isMatchLocked;

  return (
    <div className="app-shell">
      <a className="skip-link visually-hidden" href="#main-content">
        Skip to main content
      </a>

      <TrustSafetyHeader
        snapshot={snapshot}
        connectionState={ui.connectionState}
        transportMode={ui.transportMode}
        lastUpdateLocalMs={ui.lastUpdateLocalMs}
        serverHost={store.getServerHost()}
        activePage={activePage}
        selectedCameraName={selectedCamera?.name ?? null}
        lastError={snapshot ? ui.lastError : null}
        saving={saving}
        onSelectPage={handleSelectPage}
        onSwitchTransport={handleSwitchTransport}
        onToggleMatchLock={handleToggleMatchLock}
        onSaveConfig={handleSaveConfig}
        onTriggerFault={handleTriggerFault}
        onDismissError={handleDismissError}
      />

      <main id="main-content" tabIndex={-1} className="app-main">
        {!snapshot ? (
          <ConnectingState
            serverHost={store.getServerHost()}
            lastError={ui.lastError}
            lastErrorStatus={ui.lastErrorStatus}
            onLaunchReplay={() => handleSwitchTransport('replay')}
            onRetryLive={() => void store.refreshState()}
          />
        ) : activePage === 'overview' ? (
          <OverviewGrid
            snapshot={snapshot}
            store={store}
            disabled={isLocked}
            onSelectCamera={handleOpenCamera}
            onUpdateCameraConfig={handleUpdateCameraConfig}
            onIdentifyCamera={handleIdentifyCamera}
            onRescanCameras={handleRescanCameras}
            onRequestDeleteCamera={(cam) => setDeleteTargetCamera(cam)}
            onClearOfflineCameras={handleClearOfflineCameras}
            onRebindCamera={handleRebindCamera}
            getLastError={getLastError}
          />
        ) : activePage === 'camera' ? (
          <CameraTuningView
            snapshot={snapshot}
            camera={selectedCamera}
            store={store}
            disabled={isLocked}
            saving={saving}
            overlays={overlays}
            selectedTagId={selectedTagId}
            onSelectCamera={handleSwitchCamera}
            onSelectTag={setSelectedTagId}
            onToggleOverlay={handleToggleOverlay}
            onUpdateConfig={handleUpdateCameraConfig}
            onSaveConfig={handleSaveConfig}
            onIdentify={handleIdentifyCamera}
            onCaptureSnapshot={handleCaptureSnapshot}
            onOpenCopyDialog={handleOpenCopyDialog}
            onCalibrateStart={handleCalibrateStart}
            onCalibrateCapture={handleCalibrateCapture}
            onCalibrateSolve={handleCalibrateSolve}
            onCalibrateCancel={handleCalibrateCancel}
            onCalibrateDeleteSample={handleDeleteCalibrationSample}
            onCalibrateExportJson={handleExportCalibrationJson}
            onCalibrateImportJson={handleImportCalibrationJson}
            onRefreshModels={handleRefreshModels}
            onUploadModel={handleUploadModel}
          />
        ) : activePage === 'field' || activePage === 'match' ? (
          <FieldFusionView
            matchView={activePage === 'match'}
            disabled={isLocked}
            snapshot={snapshot}
            store={store}
            selectedCameraKey={selectedCamera?.stable_key ?? null}
            selectedTagId={selectedTagId}
            onSelectCamera={handleOpenCamera}
            onOpenSetup={handleOpenSetup}
          />
        ) : activePage === 'setup' ? (
          <SetupTestingView
            snapshot={snapshot}
            transportMode={ui.transportMode}
            disabled={isLocked}
            saving={saving}
            onSaveConfig={handleSaveConfig}
            onExportConfig={handleExportConfig}
            onOpenImport={handleOpenImportDialog}
            onRescanCameras={handleRescanCameras}
            onUpdateNt4={handleUpdateNt4}
            onUpdateTalos={handleUpdateTalos}
            onUpdateFusion={handleUpdateFusion}
            onSetFmsStreamPolicy={handleSetFmsStreamPolicy}
            onSetFieldLayout={handleSetFieldLayout}
            onSelectFieldMesh={handleSelectFieldMesh}
            onUploadFieldMesh={handleUploadFieldMesh}
            onRefreshFieldMeshes={handleRefreshFieldMeshes}
            onDownloadCatalogAsset={handleDownloadCatalogAsset}
            getLastError={getLastError}
            onSwitchTransport={handleSwitchTransport}
            onTriggerFault={handleTriggerFault}
          />
        ) : (
          <RecordingsView
            refreshTrigger={recVersion}
            recordingSummary={snapshot.recording}
            disabled={isLocked}
            listRecordings={listRecordings}
            onDeleteRecording={handleDeleteRecording}
            getDownloadUrl={getRecordingDownloadUrl}
            getLastError={getLastError}
            fms={snapshot.fms}
            matchRecording={snapshot.match_recording}
            listMatches={listMatches}
            getMatchTelemetry={getMatchTelemetry}
            getMatchOverlays={getMatchOverlays}
            startMatchRecording={handleStartMatchRecording}
            stopMatchRecording={handleStopMatchRecording}
            updateMatchRecordingConfig={handleUpdateMatchRecordingConfig}
            deleteMatch={handleDeleteMatch}
            getMatchVideoUrl={getMatchVideoUrl}
          />
        )}
      </main>

      {selectedCamera && snapshot && (
        <CopySettingsDialog
          open={copyDialogOpen}
          targetCamera={selectedCamera}
          allCameras={snapshot.cameras}
          disabled={isLocked}
          onClose={handleCloseCopyDialog}
          onConfirm={handleCopyCameraSettings}
        />
      )}

      <ImportConfigDialog
        open={importDialogOpen}
        disabled={isLocked}
        onClose={handleCloseImportDialog}
        onImport={handleImportConfig}
      />

      <DeleteCameraDialog
        camera={deleteTargetCamera}
        disabled={isLocked}
        onClose={handleCloseDeleteDialog}
        onConfirm={handleDeleteCamera}
      />

      <div role="status" aria-live="polite" className="visually-hidden">
        {announcement}
      </div>
    </div>
  );
}
