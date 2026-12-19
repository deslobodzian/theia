import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import {CameraTuningView} from './components/CameraTuningView';
import {FieldFusionView} from './components/FieldFusionView';
import {MatchFeeds} from './components/MatchFeeds';
import {OverviewGrid} from './components/OverviewGrid';
import {TagsTable} from './components/TagsTable';
import {formatLinkUpdateAge, TrustSafetyHeader} from './components/TrustSafetyHeader';
import {createVisionStore} from './store/visionStore';
import type {AppSnapshot, CameraState, OverlayOptions} from './types';

async function readLocalText(relativePath: string): Promise<string> {
  const fsSpecifier = 'node:fs';
  const fsMod = (await import(/* @vite-ignore */ fsSpecifier)) as {
    readFileSync(path: URL, encoding: 'utf8'): string;
  };
  return fsMod.readFileSync(new URL(relativePath, import.meta.url), 'utf8');
}

interface CssRuleBlock {
  selector: string;
  body: string;
  atContext: string[];
}

/**
 * Lightweight balanced-brace CSS block scanner so tests verify real CSS
 * declarations inside exact selector blocks (and respect @media/@container scope)
 * without external parser dependencies.
 */
function parseCssRules(css: string): CssRuleBlock[] {
  const stripped = css.replace(/\/\*[\s\S]*?\*\//g, '');
  const rules: CssRuleBlock[] = [];

  function walk(input: string, atContext: string[]): void {
    let i = 0;
    const n = input.length;
    while (i < n) {
      while (i < n && /\s/.test(input[i])) i++;
      if (i >= n) break;

      const start = i;
      while (i < n && input[i] !== '{' && input[i] !== ';') i++;
      if (i >= n) break;
      if (input[i] === ';') {
        i++;
        continue;
      }

      const prelude = input.slice(start, i).trim();
      let depth = 1;
      const bodyStart = ++i;
      while (i < n && depth > 0) {
        if (input[i] === '{') depth++;
        else if (input[i] === '}') depth--;
        i++;
      }
      const body = input.slice(bodyStart, i - 1);

      if (prelude.startsWith('@')) {
        walk(body, [...atContext, prelude]);
      } else {
        for (const sel of prelude.split(',')) {
          const trimmed = sel.trim();
          if (trimmed) {
            rules.push({selector: trimmed, body, atContext});
          }
        }
      }
    }
  }

  walk(stripped, []);
  return rules;
}

function getBaseDeclarations(rules: CssRuleBlock[], selector: string): string {
  return rules
    .filter(
      (r) =>
        r.selector === selector &&
        !r.atContext.some((c) => c.startsWith('@media') || c.startsWith('@container')),
    )
    .map((r) => r.body)
    .join('\n');
}

function getAllDeclarations(rules: CssRuleBlock[], selector: string): string {
  return rules
    .filter((r) => r.selector === selector)
    .map((r) => r.body)
    .join('\n');
}

function makeCamera(overrides: Partial<CameraState> = {}): CameraState {
  return {
    stable_key: 'cam-front',
    camera_id: 0,
    name: 'front-left',
    usb_port: 'usb-1-1',
    device_id: 'dev-1',
    enabled: true,
    status: 'ok',
    os_fault: 'none',
    fault_message: '',
    port_swapped: false,
    identify_active: false,
    identify_remaining_ms: 0,
    active_backend: 'gpu-metal-dense',
    requested_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    negotiated_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    mode_mismatch: false,
    fps_degraded: false,
    actual_fps: 60,
    latency_ms: 2.4,
    frame_age_ms: 14,
    estimated_bitrate_kbps: 420,
    frames_captured: 100,
    frames_processed: 100,
    frames_dropped: 0,
    visible_tag_count: 2,
    requested_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    capabilities: {
      manual_exposure_supported: true,
      manual_gain_supported: true,
      notice: '',
    },
    exposure_ignored: false,
    gain_ignored: false,
    calibrated_for_resolution: true,
    active_calibration_key: '1280x720',
    calibrations: {},
    calibration_session: {
      active: false,
      resolution_key: '1280x720',
      samples_captured: 0,
      min_samples: 10,
      coverage_grid: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      scale_buckets: {near: 0, mid: 0, far: 0},
      skew_diversity_ok: false,
      ready_to_solve: false,
      guidance: '',
      last_reproj_error_px: null,
      last_quality_label: null,
      error: null,
    },
    extrinsics: {
      x_m: 0.25,
      y_m: 0.15,
      z_m: 0.5,
      roll_rad: 0,
      pitch_rad: 0,
      yaw_rad: 0,
      roll_deg: 0,
      pitch_deg: 0,
      yaw_deg: 0,
    },
    detector: {
      backend: 'auto',
      family: 'tag36h11',
      quad_decimate: 1,
      quad_sigma: 0,
      cpu_threads: 2,
      refine_edges: true,
      refine_photometric_interior: false,
      allow_contiguous_3bit: false,
      max_hamming: 1,
      min_decision_margin: 20,
      min_tag_px: 10,
      gpu_pipeline_mode: 'dense',
      gpu_roi_mode: 'auto_tile',
    },
    stream: {enabled: true, max_fps: 15, scale: 0.5, quality: 72},
    latest_result: {
      camera_id: 0,
      camera_name: 'front-left',
      sequence: 42,
      capture_ns: 1000,
      frame_age_ms: 14,
      process_us: 2400,
      gpu_us: 900,
      width: 1280,
      height: 720,
      backend: 'gpu-metal-dense',
      tracked_with_esm: false,
      success: true,
      error: '',
      calibrated_for_resolution: true,
      unknown_tag_ids: [],
      is_single_tag: false,
      pose_trust: 'multi_tag',
      tags: [],
      objects: [],
      pose: {
        valid: true,
        timestamp_ns: 1000,
        x_m: 4.12,
        y_m: 2.34,
        z_m: 0,
        yaw_rad: 0.5,
        qw: 1,
        qx: 0,
        qy: 0,
        qz: 0,
        x_std_m: 0.03,
        y_std_m: 0.03,
        yaw_std_rad: 0.02,
        reproj_rms_px: 0.25,
        ambiguity_ratio: 0.04,
        tag_count: 2,
        rejected_tag_count: 0,
        used_imu_prior: false,
      },
    },
    ...overrides,
  };
}

function makeSnapshot(cameras: CameraState[]): AppSnapshot {
  return {
    version: '1.0.0',
    gpu_available: true,
    demo_mode: false,
    match_lock: false,
    unsaved_changes: false,
    config_path: '/tmp/config.json',
    bandwidth_kbps: 420,
    bandwidth_cap_kbps: 4000,
    active_fault_scenario: 'none',
    active_fault_camera: null,
    system_health: {
      os_uptime_s: 14820,
      process_uptime_s: 3420,
      rebooted_recently: false,
      thermal_state: 'Nominal',
      cpu_pct: 12,
      memory_mb: 256,
    },
    field: {
      name: '2026 FRC Rebuilt Welded',
      length_m: 16.541,
      width_m: 8.069,
      layout_version: '2026',
      layout_hash: '0123456789abcdef',
      tags: [],
    },
    nt4: {
      enabled: true,
      connected: true,
      clock_synced: true,
      resolved_address: '10.56.87.2:5810',
      server_host: '',
      server_port: 5810,
      team_number: 5687,
      table_prefix: '/vision',
      publishing_active: true,
      last_publish_age_ms: 15,
      server_offset_us: 0,
      frames_published: 120,
      warning: null,
    },
    clock_sync: {
      shared_clock: true,
      clock_domain: 'Monotonic',
      spread_ms: 1.4,
      warning: null,
    },
    fusion: {
      valid: true,
      pose_2d: {x_m: 4.12, y_m: 2.34, yaw_rad: 0.5},
      pose_3d: {x_m: 4.12, y_m: 2.34, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
      x_std_m: 0.03,
      y_std_m: 0.03,
      yaw_std_rad: 0.02,
      contributing_cameras: cameras.map((c) => c.name),
      contributing_camera_keys: cameras.map((c) => c.stable_key),
      per_camera_poses: cameras.map((c) => ({
        stable_key: c.stable_key,
        name: c.name,
        valid: true,
        included_in_fusion: true,
        exclude_reason: null,
        pose_2d: {x_m: 4.12, y_m: 2.34, yaw_rad: 0.5},
        pose_3d: {x_m: 4.12, y_m: 2.34, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
        tag_count: c.visible_tag_count,
        pose_trust: 'multi_tag',
        ambiguity_ratio: 0.04,
        reproj_rms_px: 0.25,
        frame_age_ms: c.frame_age_ms,
      })),
      max_disagreement_m: 0.04,
      max_disagreement_deg: 0.6,
      disagreement_threshold_m: 0.25,
      disagreement_threshold_deg: 8.0,
      disagreement_alert: false,
    },
    devices: [],
    recording: {
      output_dir: '/tmp/recordings',
      frames_written: 0,
      bytes_written: 0,
    },
    cameras,
  };
}

describe('Telemetry & age-update layout stability invariants', async () => {
  const stylesCss = await readLocalText('./styles.css');
  const rules = parseCssRules(stylesCss);

  // Pin monotonic clock so tests using fixed applySnapshot timestamps (1000..1150 ms)
  // never flake into STALE (>500 ms) when the test suite runs longer than 1.5 s.
  beforeEach(() => {
    vi.spyOn(performance, 'now').mockReturnValue(1150);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('loads the real stylesheet with component rules (never stubbed empty)', () => {
    expect(stylesCss.length).toBeGreaterThan(1000);
    expect(rules.length).toBeGreaterThan(50);
  });

  it('prevents .trust-strip cells from resizing or re-wrapping siblings on age/uptime/clock/NT4 updates', () => {
    const trustCell = getBaseDeclarations(rules, '.trust-cell');
    expect(trustCell).toMatch(/flex-wrap:\s*nowrap/);

    const linkAge = getBaseDeclarations(rules, '.trust-link-age');
    expect(linkAge).toMatch(/min-inline-size:\s*min\(\s*24ch,/);
    expect(linkAge).toMatch(/white-space:\s*nowrap/);
    expect(linkAge).toMatch(/display:\s*inline-block/);

    const nt4FieldMono = getBaseDeclarations(rules, '.trust-nt4-addr');
    expect(nt4FieldMono).toMatch(/min-inline-size:\s*0/);
    expect(nt4FieldMono).toMatch(/max-inline-size:\s*100%/);

    const mobileTrustMono = rules
      .filter(
        (r) =>
          r.selector === '.trust-cell-mono' &&
          r.atContext.some((c) => c.includes('max-width: 640px')),
      )
      .map((r) => r.body)
      .join('\n');
    expect(mobileTrustMono).toMatch(/white-space:\s*normal/);
    expect(mobileTrustMono).toMatch(/overflow-wrap:\s*anywhere/);

    for (const badgeSel of [
      '.trust-badge-link',
      '.trust-badge-demo',
      '.trust-badge-thermal',
      '.trust-badge-nt4',
      '.trust-badge-clock',
      '.trust-badge-persistence',
    ]) {
      const decls = getBaseDeclarations(rules, badgeSel);
      expect(decls, `${badgeSel} must clamp ch min-inline-size with min(...)`).toMatch(
        /min-inline-size:\s*min\(\s*calc\([^)]*ch[^)]*\)/,
      );
    }
  });

  it('keeps all header readings on the same two baselines across severity changes', () => {
    const cell = getBaseDeclarations(rules, '.trust-cell');
    expect(cell).toMatch(/flex-direction:\s*column/);
    expect(cell).toMatch(/align-items:\s*flex-start/);

    const status = getBaseDeclarations(rules, '.trust-strip .badge');
    const value = getBaseDeclarations(rules, '.trust-cell-mono');
    expect(status).toMatch(/border-radius:\s*0/);
    expect(status).toMatch(/padding:\s*0/);
    expect(status).toMatch(/justify-content:\s*flex-start/);
    for (const reading of [status, value]) {
      expect(reading).toMatch(/line-height:\s*var\(--trust-value-height\)/);
      expect(reading).toMatch(/font-variant-numeric:\s*tabular-nums/);
    }
    expect(rules.some((rule) => rule.selector.includes('.trust-strip:has(.trust-cell[data-severity'))).toBe(false);
  });

  it('prevents .telemetry-bar KPIs from reflowing grid columns or wrapping live values onto 2 lines', () => {
    const telemetryBar = getBaseDeclarations(rules, '.telemetry-bar');
    const minColMatch = telemetryBar.match(/minmax\(\s*(?:min\(\s*)?(\d+)px/);
    expect(minColMatch, '.telemetry-bar must size columns via minmax(...)').not.toBeNull();
    expect(Number(minColMatch?.[1] ?? 0)).toBeGreaterThanOrEqual(140);

    const telemetryKpi = getBaseDeclarations(rules, '.telemetry-kpi');
    expect(telemetryKpi).toMatch(/min-inline-size:\s*0/);
    expect(telemetryKpi).toMatch(/contain:\s*layout\s+style/);

    const telemetryKpiVal = getBaseDeclarations(rules, '.telemetry-kpi-val');
    expect(telemetryKpiVal).toMatch(/white-space:\s*nowrap/);
    expect(telemetryKpiVal).toMatch(/font-variant-numeric:\s*tabular-nums/);

    const telemetryBadge = getBaseDeclarations(rules, '.telemetry-kpi .badge');
    expect(telemetryBadge).toMatch(/white-space:\s*nowrap/);
    expect(telemetryBadge).not.toMatch(/white-space:\s*normal/);

    const telemetryBadgeSlot = getBaseDeclarations(rules, '.telemetry-kpi-badge-slot');
    expect(telemetryBadgeSlot).toMatch(/min-block-size:\s*max\(\s*22px,/);

    const kpiLabel = getBaseDeclarations(rules, '.kpi-focal-label');
    expect(kpiLabel).toMatch(/min-inline-size:\s*0/);
    expect(kpiLabel).toMatch(/overflow:\s*hidden/);
    expect(kpiLabel).toMatch(/text-overflow:\s*ellipsis/);
  });

  it('prevents overview camera cards from jumping border thickness or wrapping live metric rows', () => {
    for (const stateSel of ['.cam-card-fault', '.cam-card-warn', '.cam-card-identify']) {
      const decls = getAllDeclarations(rules, stateSel);
      expect(decls, `${stateSel} must not alter border-width`).not.toMatch(/border-width:/);
      expect(decls, `${stateSel} must emphasize via inset box-shadow`).toMatch(
        /box-shadow:\s*inset\s+0\s+0\s+0\s+1px/,
      );
    }

    const metricSub = getBaseDeclarations(rules, '.metric-sub');
    expect(metricSub).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(metricSub).toMatch(/white-space:\s*nowrap/);
    expect(metricSub).toMatch(/overflow:\s*hidden/);
    expect(metricSub).toMatch(/text-overflow:\s*ellipsis/);

    const metricVal = getBaseDeclarations(rules, '.metric-val');
    expect(metricVal).toMatch(/white-space:\s*nowrap/);

    const metricAgeVal = getBaseDeclarations(rules, '.metric-age-val');
    expect(metricAgeVal).toMatch(/min-inline-size:\s*\d+ch/);
    expect(metricAgeVal).toMatch(/white-space:\s*nowrap/);

    const bwBlock = getBaseDeclarations(rules, '.bandwidth-meter-block');
    const bwWidthMatch = bwBlock.match(/inline-size:\s*min\(\s*(\d+)px,\s*100%\s*\)/);
    expect(bwWidthMatch).not.toBeNull();
    expect(Number(bwWidthMatch?.[1] ?? 0)).toBeGreaterThanOrEqual(360);

    const bwBadge = getBaseDeclarations(rules, '.bandwidth-badge');
    expect(bwBadge).toMatch(/min-inline-size:\s*min\(\s*calc\([^)]*ch[^)]*\),\s*100%\s*\)/);
  });

  it('stabilizes Field & Fusion live pose-age/clock badges and Safari-safe numeric table columns', () => {
    const poseAgeBadge = getBaseDeclarations(rules, '.field-pose-age-badge');
    expect(poseAgeBadge).toMatch(/min-inline-size:\s*min\(\s*calc\([^)]*ch[^)]*\)/);

    const spreadSlot = getBaseDeclarations(rules, '.num-slot-ms');
    expect(spreadSlot).toMatch(/min-inline-size:\s*\d+ch/);
    expect(spreadSlot).toMatch(/font-variant-numeric:\s*tabular-nums/);

    // Safari/WebKit ignores min-inline-size on table-cell unless inline-size or inner wrapper is sized.
    for (const colSel of ['.col-pose-val', '.col-age-ms', '.col-trust', '.col-fusion']) {
      const decls = getBaseDeclarations(rules, colSel);
      expect(decls, `${colSel} must set inline-size for Safari table-cell support`).toMatch(
        /(?:^|\s)inline-size:\s*[^;]*ch/,
      );
      expect(decls, `${colSel} must set min-inline-size`).toMatch(/min-inline-size:\s*[^;]*ch/);
    }

    const trustGroup = getBaseDeclarations(rules, '.col-trust .table-inline-group');
    expect(trustGroup).toMatch(/min-inline-size:\s*[^;]*ch/);

    const fusionBadge = getBaseDeclarations(rules, '.col-fusion > .badge');
    expect(fusionBadge).toMatch(/min-inline-size:\s*[^;]*ch/);

    const mobileTableCell = rules
      .filter(
        (r) =>
          r.selector === '.data-table-responsive td' &&
          r.atContext.some((c) => c.includes('inline-size < 520px')),
      )
      .map((r) => r.body)
      .join('\n');
    expect(mobileTableCell).toMatch(/inline-size:\s*auto/);
    expect(mobileTableCell).toMatch(/min-inline-size:\s*0/);

    const badgeLabel = getBaseDeclarations(rules, '.badge-label');
    expect(badgeLabel).toMatch(/min-inline-size:\s*0/);
  });

  function renderTuning(
    snapshot: AppSnapshot,
    camera: CameraState,
    store: ReturnType<typeof createVisionStore>,
  ) {
    const overlays: OverlayOptions = {
      showQuads: true,
      showCornerIndices: false,
      showTagIds: true,
      showRejected: false,
      showObjects: true,
      showDepth: true,
      showCrosshair: false,
    };
    return renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot,
        camera,
        store,
        disabled: false,
        saving: false,
        overlays,
        selectedTagId: null,
        onSelectCamera: () => {},
        onSelectTag: () => {},
        onToggleOverlay: () => {},
        onUpdateConfig: async () => {},
        onSaveConfig: async () => {},
        onIdentify: async () => {},
        onCaptureSnapshot: async () => {},
        onOpenCopyDialog: () => {},
        onCalibrateStart: async () => {},
        onCalibrateCapture: async () => {},
        onCalibrateSolve: async () => {},
        onCalibrateCancel: async () => {},
        onCalibrateDeleteSample: async () => {},
        onCalibrateExportJson: async () => null,
        onCalibrateImportJson: async () => null,
      }),
    );
  }

  it.each(['overview', 'camera', 'match'])(
    'keeps single-tag trust in place on %s without suppressing independent alerts',
    (view) => {
      const camera = makeCamera();
      const snapshot = makeSnapshot([camera]);
      const store = createVisionStore({initialMode: 'live'});
      const render = () => {
        store.applySnapshot(snapshot, performance.now());
        if (view === 'camera') return renderTuning(snapshot, camera, store);
        if (view === 'match') return renderToStaticMarkup(createElement(MatchFeeds, {snapshot, store}));
        return renderToStaticMarkup(createElement(OverviewGrid, {
          snapshot, store, disabled: false, onSelectCamera: vi.fn(),
          onUpdateCameraConfig: vi.fn(), onIdentifyCamera: vi.fn(),
          onRescanCameras: vi.fn(), onRequestDeleteCamera: vi.fn(),
        }));
      };

      const result = camera.latest_result!;
      for (const single of [false, true, false, true]) {
        result.is_single_tag = single;
        result.pose_trust = single ? 'single_tag_low_trust' : 'multi_tag';
        camera.visible_tag_count = result.pose.tag_count = single ? 1 : 2;
        const html = render();
        expect(html).not.toContain('alert-banner');
        expect(html).not.toContain('cam-card-warn');
        expect(html).toContain(single ? '>LOW TRUST<' : '>MULTI-TAG<');
        if (single) expect(html).toContain('Single-Tag Pose (Low Trust)');
      }

      result.high_ambiguity_warning = true;
      expect(render()).toContain('High Ambiguity Warning');
      camera.extrinsics_valid = false;
      expect(render()).toContain('Invalid Saved Camera Extrinsics');
    },
  );

  it('wires stability classes and consistent sub-second/second age formatting in rendered views', () => {
    vi.spyOn(performance, 'now').mockReturnValue(1000);
    try {
      const camFresh = makeCamera({stable_key: 'cam-a', name: 'front-left', frame_age_ms: 14});
      const camStale = makeCamera({
        stable_key: 'cam-b',
        name: 'front-right',
        status: 'stale',
        frame_age_ms: 2450,
      });
      const snapshot = makeSnapshot([camFresh, camStale]);
      const store = createVisionStore({initialMode: 'live'});
      store.applySnapshot(snapshot, 1000);

      const headerHtml = renderToStaticMarkup(
        createElement(TrustSafetyHeader, {
          snapshot,
          connectionState: 'connected',
          transportMode: 'live',
          lastUpdateLocalMs: 950,
          activePage: 'overview',
          selectedCameraName: camFresh.name,
          serverHost: '10.56.87.11:5805',
          lastError: null,
          saving: false,
          onSelectPage: () => {},
          onSwitchTransport: () => {},
          onToggleMatchLock: async () => {},
          onSaveConfig: async () => {},
          onTriggerFault: async () => {},
          onDismissError: () => {},
        }),
      );
      expect(headerHtml).toContain('trust-link-age');
      expect(headerHtml).toContain('>Server address</span><span class="trust-cell-mono trust-link-host">10.56.87.11:5805<');
      expect(headerHtml).toContain('>Robot address</span><span class="trust-cell-mono trust-nt4-addr">10.56.87.2:5810<');
      expect(headerHtml).toContain('trust-badge-thermal');
      expect(headerHtml).toContain('OS uptime');
      expect(headerHtml).toContain('trust-badge-clock');
      expect(headerHtml).toContain('trust-badge-nt4');
      expect(headerHtml).toContain('trust-badge-persistence');
      // Field cell shows clean field name without truncated SHA clutter in visible text
      expect(headerHtml).toContain('>2026 FRC Rebuilt Welded<');
      expect(headerHtml).not.toContain('trust-field-hash');

      const overviewHtml = renderToStaticMarkup(
        createElement(OverviewGrid, {
          snapshot,
          store,
          disabled: false,
          onSelectCamera: () => {},
          onUpdateCameraConfig: async () => {},
          onIdentifyCamera: async () => {},
          onRescanCameras: async () => {},
          onRequestDeleteCamera: () => {},
        }),
      );
      expect(overviewHtml).toContain('metric-age-val');
      expect(overviewHtml).toContain('bandwidth-badge');
      // Stale >= 1000 ms camera renders seconds consistently with the rAF loop (no ms <-> s flicker).
      expect(overviewHtml).toContain('2.5 s');

      const tuningHtml = renderTuning(snapshot, camStale, store);
      expect(tuningHtml).toContain('telemetry-kpi-badge-slot');
      expect(tuningHtml).toContain('telemetry-age-val');
      expect(tuningHtml).toContain('2.45 s');

      const fieldHtml = renderToStaticMarkup(
        createElement(FieldFusionView, {
          snapshot,
          store,
          selectedCameraKey: camFresh.stable_key,
          selectedTagId: null,
          onSelectCamera: () => {},
          onOpenSetup: () => {},
        }),
      );
      expect(fieldHtml).toContain('field-pose-age-badge');
      expect(fieldHtml).toContain('num-slot-ms');
      expect(fieldHtml).toContain('col-age-ms');
      expect(fieldHtml).toContain('title="Camera Disagreement"');
    } finally {
      vi.restoreAllMocks();
    }
  });

  it('keeps formatLinkUpdateAge bounded within the 24ch reserved slot across 1-digit to multi-minute values', () => {
    const samples: [number | null, string][] = [
      [null, 'awaiting heartbeat'],
      [0, 'last update 0 ms ago'],
      [42, 'last update 42 ms ago'],
      [165, 'last update 165 ms ago'],
      [9999, 'last update 9999 ms ago'],
      [10_000, 'last update 10.0 s ago'],
      [184_231, 'last update 184.2 s ago'],
    ];
    for (const [input, expected] of samples) {
      const formatted = formatLinkUpdateAge(input);
      expect(formatted).toBe(expected);
      expect(formatted.length).toBeLessThanOrEqual(24);
    }
  });

  it('keeps UI 100% offline-capable with zero external CDN URLs, inline SVG favicon, and dark pre-mount default in index.html', async () => {
    const indexHtml = await readLocalText('../index.html');
    expect(indexHtml).not.toMatch(/https?:\/\//i);
    expect(stylesCss).not.toMatch(/https?:\/\//i);
    expect(indexHtml).toContain('rel="icon"');
    expect(indexHtml).toContain('data:image/svg+xml;base64,');
    expect(indexHtml).toContain('data-theme="dark"');
    expect(indexHtml).toContain('content="dark"');
  });

  it('enforces the strict 5-step typography scale (>= 11px floor), calm exception-first badges, Forced Colors Mode tab indicators, and shared workspace classes', () => {
    const rootDecl = getBaseDeclarations(rules, ':root');
    expect(rootDecl).toMatch(/--text-micro:\s*11px/);
    expect(rootDecl).toMatch(/--text-sm:\s*12px/);
    expect(rootDecl).toMatch(/--text-base:\s*13px/);
    expect(rootDecl).toMatch(/--text-lg:\s*15px/);
    expect(rootDecl).toMatch(/--text-kpi:\s*20px/);
    expect(rootDecl).toMatch(/color-scheme:\s*dark/);
    expect(rootDecl).toMatch(/accent-color:\s*var\(--primary\)/);

    // Every font-size declaration must use the 5-step tokens (never < 11px or fractional rem sizes).
    const fontSizes = [...stylesCss.matchAll(/font-size:\s*([^;]+);/g)].map((m) => m[1].trim());
    expect(fontSizes.length).toBeGreaterThan(20);
    for (const val of fontSizes) {
      expect(val, `font-size "${val}" must use a 5-step --text-* token`).toMatch(
        /^var\(--text-(?:micro|sm|base|lg|kpi)\)$/,
      );
    }

    // Single-line desktop status strip with zero wrapping
    const trustStrip = getBaseDeclarations(rules, '.trust-strip');
    expect(trustStrip).toMatch(/flex-wrap:\s*nowrap/);

    // Calm exception-first nominal badge (transparent surface, no glowing green pill)
    const badgeOk = getBaseDeclarations(rules, '.badge-ok');
    expect(badgeOk).toMatch(/background-color:\s*transparent/);
    expect(badgeOk).toMatch(/border-color:\s*transparent/);

    // Forced Colors Mode safe border-underline active indicators
    expect(getBaseDeclarations(rules, ".tab-btn[aria-selected='true']::after")).toMatch(
      /border-block-end:\s*2px\s+solid/,
    );
    expect(getBaseDeclarations(rules, '.nav-btn-active::after')).toMatch(
      /border-block-end:\s*2px\s+solid/,
    );
    const forcedColorsRules = rules.filter((r) =>
      r.atContext.some((c) => c.includes('forced-colors: active')),
    );
    expect(forcedColorsRules.some((r) => r.body.includes('Highlight'))).toBe(true);

    // Overview toolbar prevents Bandwidth label truncation & Rescan button squishing
    const bwLabel = getBaseDeclarations(rules, '.bandwidth-label');
    expect(bwLabel).toMatch(/white-space:\s*nowrap/);
    expect(bwLabel).toMatch(/flex-shrink:\s*0/);
    expect(bwLabel).not.toMatch(/text-overflow:\s*ellipsis/);

    const btnBase = getBaseDeclarations(rules, '.btn');
    expect(btnBase).toMatch(/flex-shrink:\s*0/);
    expect(btnBase).toMatch(/white-space:\s*nowrap/);

    const bwActions = getBaseDeclarations(rules, '.bandwidth-bar-actions');
    expect(bwActions).toMatch(/flex:\s*1\s+1\s+auto/);

    // Form column separation & 4-column diagnostics grid
    expect(getBaseDeclarations(rules, '.grid-2')).toMatch(/gap:\s*var\(--sp-3\)\s+var\(--sp-4\)/);
    expect(getBaseDeclarations(rules, '.diagnostics-grid')).toMatch(
      /grid-template-columns:\s*repeat\(4,\s*minmax\(0,\s*1fr\)\)/,
    );
    expect(getBaseDeclarations(rules, '.diag-item:not(.diag-item-wide) .diag-wrap-value')).toMatch(
      /text-overflow:\s*ellipsis/,
    );

    // Shared layout & control classes for views
    expect(getBaseDeclarations(rules, '.camera-workspace')).toMatch(/100dvh/);
    expect(getBaseDeclarations(rules, '.tuning-drawer-body')).toMatch(/overflow-y:\s*auto/);
    expect(getBaseDeclarations(rules, '.drawer-sticky-footer')).toMatch(/position:\s*sticky/);
    expect(getBaseDeclarations(rules, '.field-cockpit')).toMatch(/1\.85fr/);
    expect(getBaseDeclarations(rules, '.panel-disclosure > summary')).toMatch(/list-style:\s*none/);
    expect(getBaseDeclarations(rules, '.file-picker-btn')).toMatch(/display:\s*inline-flex/);
    expect(getBaseDeclarations(rules, '.btn-row-split')).toMatch(/repeat\(2,/);
  });

  it('renders single non-duplicated --demo banner and compact Overview toolbar without competing primary Tune buttons', () => {
    const cam = makeCamera({stable_key: 'cam-a', name: 'front-left'});
    const snapshot = makeSnapshot([cam]);
    snapshot.demo_mode = true;
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const headerHtml = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot,
        connectionState: 'connected',
        transportMode: 'live',
        lastUpdateLocalMs: 950,
        activePage: 'overview',
        selectedCameraName: cam.name,
        lastError: null,
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => {},
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );
    // SIMULATED (--demo) appears once in the slim alert bar, not duplicated in Row 2.
    expect(headerHtml.match(/SIMULATED \(--demo\)/g)?.length).toBe(1);
    expect(headerHtml).not.toContain('trust-cell-demo');

    const overviewHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    expect(overviewHtml).toContain('overview-toolbar');
    expect(overviewHtml).toContain('<span class="bandwidth-label">Bandwidth</span>');
    expect(overviewHtml).toContain('Rescan USB Cameras');
    expect(overviewHtml).toContain('cam-card-tune-btn');
    expect(overviewHtml).not.toMatch(/class="[^"]*btn-primary[^"]*"[^>]*>[\s\S]*?Tune/);
  });

  it('keeps Camera page warnings out of document flow so appearing/clearing alerts never shift the workspace', () => {
    // 1. CSS invariants: alert overlay is position: absolute inside .viewport-frame,
    //    passes canvas clicks through, contains scroll, and desktop stage header never wraps.
    const viewportFrame = getBaseDeclarations(rules, '.viewport-frame');
    expect(viewportFrame).toMatch(/position:\s*relative/);

    const overlay = getBaseDeclarations(rules, '.viewport-alert-overlay');
    expect(overlay).toMatch(/position:\s*absolute/);
    expect(overlay).toMatch(/pointer-events:\s*none/);
    expect(overlay).toMatch(/overscroll-behavior:\s*contain/);

    const overlayStack = getBaseDeclarations(rules, '.viewport-alert-sheet > .alert-stack');
    expect(overlayStack).toMatch(/pointer-events:\s*auto/);

    const stageHeader = getBaseDeclarations(rules, '.camera-stage-header');
    expect(stageHeader).toMatch(/flex-wrap:\s*nowrap/);

    const stageLead = getBaseDeclarations(rules, '.camera-stage-header-lead');
    expect(stageLead).toMatch(/min-inline-size:\s*0/);
    expect(stageLead).toMatch(/flex-wrap:\s*nowrap/);

    // 2. DOM invariants: when alerts appear on CameraTuningView, ZERO alert-banner
    //    elements render before .camera-workspace; they render strictly inside
    //    .viewport-frame > .viewport-alert-overlay with a collapse control.
    const camera = makeCamera();
    camera.latest_result!.high_ambiguity_warning = true;
    camera.fps_degraded = true;
    const snapshot = makeSnapshot([camera]);
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const htmlWithAlerts = renderTuning(snapshot, camera, store);
    const workspaceIdx = htmlWithAlerts.indexOf('class="camera-workspace"');
    const viewportIdx = htmlWithAlerts.indexOf('class="viewport-frame"');
    const overlayIdx = htmlWithAlerts.indexOf('class="viewport-alert-overlay"');
    const alertIdx = htmlWithAlerts.indexOf('alert-banner');
    const telemetryIdx = htmlWithAlerts.indexOf('class="telemetry-bar');

    expect(workspaceIdx).toBeGreaterThan(-1);
    expect(viewportIdx).toBeGreaterThan(workspaceIdx);
    expect(overlayIdx).toBeGreaterThan(viewportIdx);
    expect(alertIdx).toBeGreaterThan(overlayIdx);
    expect(alertIdx).toBeLessThan(telemetryIdx);
    expect(htmlWithAlerts.slice(0, workspaceIdx)).not.toContain('alert-banner');
    expect(htmlWithAlerts.slice(0, workspaceIdx)).not.toContain('alert-stack');
    expect(htmlWithAlerts).toContain('High Ambiguity Warning');
    expect(htmlWithAlerts).toContain('Half FPS / Capture Mode Mismatch');
    expect(htmlWithAlerts).toContain('viewport-alert-collapse-btn');

    // 3. Clearing alerts removes only the absolute overlay, leaving the workspace DOM skeleton identical.
    camera.latest_result!.high_ambiguity_warning = false;
    camera.fps_degraded = false;
    store.applySnapshot(snapshot, 1050);
    const htmlCleared = renderTuning(snapshot, camera, store);
    expect(htmlCleared).not.toContain('viewport-alert-overlay');
    expect(htmlCleared).not.toContain('alert-banner');
    expect(htmlCleared.slice(0, htmlCleared.indexOf('class="camera-workspace"'))).toBe(
      htmlWithAlerts.slice(0, workspaceIdx),
    );
  });

  it('keeps Field & Fusion and Match View warnings out of document flow so appearing/clearing alerts never shift the cockpit', () => {
    // 1. CSS invariants for Field & Fusion and Match View overlays & single-row headers/grids.
    const fieldStage = getBaseDeclarations(rules, '.field-canvas-stage');
    expect(fieldStage).toMatch(/position:\s*relative/);

    const fusedHeader = getBaseDeclarations(rules, '.field-fused-header');
    expect(fusedHeader).toMatch(/flex-wrap:\s*nowrap/);

    const poseStatusBadge = getBaseDeclarations(rules, '.field-pose-status-badge');
    expect(poseStatusBadge).toMatch(/min-inline-size:\s*min\(\s*calc\([^)]*ch/);

    const contribHeader = getBaseDeclarations(rules, '.field-contributing-header');
    expect(contribHeader).toMatch(/flex-wrap:\s*nowrap/);

    const contribSummary = getBaseDeclarations(rules, '.field-contributing-summary');
    expect(contribSummary).toMatch(/min-inline-size:\s*min\(\s*calc\([^)]*ch/);

    const contribGrid = getBaseDeclarations(rules, '.field-contributing-grid');
    expect(contribGrid).toMatch(/display:\s*grid/);
    expect(contribGrid).toMatch(/grid-template-columns:\s*repeat\(2,/);

    const matchPreview = getBaseDeclarations(rules, '.match-preview');
    expect(matchPreview).toMatch(/position:\s*relative/);
    expect(matchPreview).toMatch(/overflow:\s*hidden/);

    const matchFeedRow = getBaseDeclarations(rules, '.match-feed .row-between');
    expect(matchFeedRow).toMatch(/flex-wrap:\s*nowrap/);

    const matchOverlayStack = getBaseDeclarations(
      rules,
      '.match-preview-alert-overlay > .alert-stack',
    );
    expect(matchOverlayStack).toMatch(/pointer-events:\s*auto/);

    // 2. Field & Fusion DOM invariants: alerts render strictly inside .field-canvas-stage > .viewport-alert-overlay.
    const camA = makeCamera({stable_key: 'cam-a', name: 'front-left'});
    const camB = makeCamera({stable_key: 'cam-b', name: 'front-right'});
    camA.latest_result!.unknown_tag_ids = [99];
    const snapshot = makeSnapshot([camA, camB]);
    snapshot.fusion.disagreement_alert = true;
    snapshot.fusion.max_disagreement_m = 0.85;
    snapshot.fusion.max_disagreement_deg = 14.2;
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const renderField = (matchView = false) =>
      renderToStaticMarkup(
        createElement(FieldFusionView, {
          matchView,
          snapshot,
          store,
          selectedCameraKey: camA.stable_key,
          selectedTagId: null,
          onSelectCamera: () => {},
          onOpenSetup: () => {},
        }),
      );

    for (const matchView of [false, true]) {
      const layoutClass = matchView ? 'class="match-layout"' : 'class="field-cockpit"';
      const htmlWithAlerts = renderField(matchView);
      const layoutIdx = htmlWithAlerts.indexOf(layoutClass);
      const stageIdx = htmlWithAlerts.indexOf('class="field-canvas-stage"');
      const overlayIdx = htmlWithAlerts.indexOf('class="viewport-alert-overlay"');
      const alertIdx = htmlWithAlerts.indexOf('alert-banner');
      const footerIdx = htmlWithAlerts.indexOf('field-map-footer');

      expect(layoutIdx).toBeGreaterThan(-1);
      expect(stageIdx).toBeGreaterThan(layoutIdx);
      expect(overlayIdx).toBeGreaterThan(stageIdx);
      expect(alertIdx).toBeGreaterThan(overlayIdx);
      expect(alertIdx).toBeLessThan(footerIdx);
      expect(htmlWithAlerts.slice(0, layoutIdx)).not.toContain('alert-banner');
      expect(htmlWithAlerts.slice(0, layoutIdx)).not.toContain('alert-stack');
      expect(htmlWithAlerts).toContain('CAMERAS DISAGREE ON ROBOT POSE');
      expect(htmlWithAlerts).toContain('WRONG FIELD LAYOUT DETECTED');
      expect(htmlWithAlerts).toContain('viewport-alert-collapse-btn');
      expect(htmlWithAlerts).toContain('field-contributing-grid');
      expect(htmlWithAlerts).toContain('field-fused-header');
      if (matchView) {
        expect(htmlWithAlerts).not.toContain('Configure Field / NT4');
      } else {
        expect(htmlWithAlerts).toContain('Configure Field / NT4');
      }
    }

    // 3. Contributing cameras keep permanent grid slots regardless of 2 -> 1 -> 0 active contributors.
    const extractChips = (html: string) =>
      [...html.matchAll(/class="badge badge-(ok|neutral) field-contributing-chip"[^>]*>[\s\S]*?<span class="badge-label">([^<]+)<\/span>/g)].map(
        (m) => [m[1], m[2]],
      );
    expect(extractChips(renderField(false))).toEqual([
      ['ok', 'front-left'],
      ['ok', 'front-right'],
    ]);
    expect(renderField(false)).toContain('2 / 2 active');

    snapshot.fusion.contributing_cameras = ['front-right'];
    snapshot.fusion.contributing_camera_keys = ['cam-b'];
    const htmlOneContrib = renderField(false);
    expect(extractChips(htmlOneContrib)).toEqual([
      ['neutral', 'front-left'],
      ['ok', 'front-right'],
    ]);
    expect(htmlOneContrib).toContain('1 / 2 active');

    snapshot.fusion.contributing_cameras = [];
    snapshot.fusion.contributing_camera_keys = [];
    const htmlZeroContrib = renderField(false);
    expect(extractChips(htmlZeroContrib)).toEqual([
      ['neutral', 'front-left'],
      ['neutral', 'front-right'],
    ]);
    expect(htmlZeroContrib).toContain('None contributing');

    // 4. Clearing field alerts & invalidating fusion leaves prefix identical and keeps pose-age badge slot mounted.
    const prefixWithAlerts = renderField(false).slice(
      0,
      renderField(false).indexOf('class="field-cockpit"'),
    );
    snapshot.fusion.disagreement_alert = false;
    snapshot.fusion.valid = false;
    camA.latest_result!.unknown_tag_ids = [];
    store.applySnapshot(snapshot, 1050);

    const htmlCleared = renderField(false);
    expect(htmlCleared).not.toContain('viewport-alert-overlay');
    expect(htmlCleared).not.toContain('alert-banner');
    expect(htmlCleared.slice(0, htmlCleared.indexOf('class="field-cockpit"'))).toBe(
      prefixWithAlerts,
    );
    expect(htmlCleared).toContain('field-pose-age-badge');
    expect(htmlCleared).toContain('Pose Age —');

    // 5. MatchFeeds DOM invariants: camera alerts render strictly inside .match-preview > .viewport-alert-overlay.
    camA.latest_result!.high_ambiguity_warning = true;
    camA.fps_degraded = true;
    store.applySnapshot(snapshot, 1100);
    const matchFeedsHtml = renderToStaticMarkup(
      createElement(MatchFeeds, {snapshot, store}),
    );
    const previewIdx = matchFeedsHtml.indexOf('class="match-preview"');
    const previewOverlayIdx = matchFeedsHtml.indexOf('match-preview-alert-overlay');
    const previewAlertIdx = matchFeedsHtml.indexOf('High Ambiguity Warning');
    const footerStreamIdx = matchFeedsHtml.indexOf('Live', previewIdx);

    expect(previewIdx).toBeGreaterThan(-1);
    expect(previewOverlayIdx).toBeGreaterThan(previewIdx);
    expect(previewAlertIdx).toBeGreaterThan(previewOverlayIdx);
    expect(previewAlertIdx).toBeLessThan(footerStreamIdx);

    camA.latest_result!.high_ambiguity_warning = false;
    camA.fps_degraded = false;
    store.applySnapshot(snapshot, 1150);
    const matchFeedsCleared = renderToStaticMarkup(
      createElement(MatchFeeds, {snapshot, store}),
    );
    expect(matchFeedsCleared).not.toContain('match-preview-alert-overlay');
    expect(matchFeedsCleared).not.toContain('alert-banner');
  });

  it('prevents Live Detected AprilTags, Overview cards/alerts, camera switcher, and StatusBadge transitions from jumping', () => {
    // 1. Live Detected AprilTags table: fixed height, fixed Safari-safe column widths, deterministic ID sort.
    const tagsWrapper = getBaseDeclarations(rules, '.tags-table-wrapper');
    expect(tagsWrapper).toMatch(/block-size:\s*224px/);

    const tagsCountSlot = getBaseDeclarations(rules, '.tags-count-slot');
    expect(tagsCountSlot).toMatch(/min-inline-size:\s*\d+ch/);
    expect(tagsCountSlot).toMatch(/font-variant-numeric:\s*tabular-nums/);

    for (const colSel of [
      '.col-tag-id',
      '.col-dist-m',
      '.col-ambiguity',
      '.col-reproj-px',
      '.col-margin',
    ]) {
      const decls = getBaseDeclarations(rules, colSel);
      expect(decls, `${colSel} must set inline-size`).toMatch(/(?:^|\s)inline-size:\s*[^;]*ch/);
      expect(decls, `${colSel} must set min-inline-size`).toMatch(/min-inline-size:\s*[^;]*ch/);
    }

    const cam = makeCamera();
    cam.latest_result!.tags = [
      {
        tag_id: 14,
        family: 'tag36h11',
        hamming: 0,
        decision_margin: 50,
        center_px: [100, 100],
        corners_px: [90, 90, 110, 90, 110, 110, 90, 110],
        range_m: 3.2,
        ambiguity: 0.02,
        reprojection_error_px: 0.3,
        valid: true,
        reject_reason: null,
        in_layout: true,
      },
      {
        tag_id: 2,
        family: 'tag36h11',
        hamming: 0,
        decision_margin: 80,
        center_px: [200, 100],
        corners_px: [190, 90, 210, 90, 210, 110, 190, 110],
        range_m: 1.5,
        ambiguity: 0.01,
        reprojection_error_px: 0.2,
        valid: true,
        reject_reason: null,
        in_layout: true,
      },
      {
        tag_id: 7,
        family: 'tag36h11',
        hamming: 0,
        decision_margin: 65,
        center_px: [300, 100],
        corners_px: [290, 90, 310, 90, 310, 110, 290, 110],
        range_m: 2.1,
        ambiguity: 0.04,
        reprojection_error_px: 0.25,
        valid: true,
        reject_reason: null,
        in_layout: true,
      },
    ];
    const tagsHtml = renderToStaticMarkup(
      createElement(TagsTable, {
        camera: cam,
        selectedTagId: null,
        onSelectTag: () => {},
      }),
    );
    expect(tagsHtml).toContain('tags-table-wrapper');
    const idx2 = tagsHtml.indexOf('#2');
    const idx7 = tagsHtml.indexOf('#7');
    const idx14 = tagsHtml.indexOf('#14');
    expect(idx2).toBeGreaterThan(-1);
    expect(idx7).toBeGreaterThan(idx2);
    expect(idx14).toBeGreaterThan(idx7);

    // 2. Uniform badge geometry: fixed 12px indicator slot and no padding-inline reduction on .badge-ok.
    const badgeIndicator = getBaseDeclarations(rules, '.badge-indicator');
    expect(badgeIndicator).toMatch(/inline-size:\s*12px/);
    expect(badgeIndicator).toMatch(/block-size:\s*12px/);
    const badgeOk = getBaseDeclarations(rules, '.badge-ok');
    expect(badgeOk).not.toMatch(/padding-inline:/);

    // 3. Overview Grid: disagreement & per-card alerts render strictly in non-flow overlays.
    expect(getBaseDeclarations(rules, '.overview-grid-stage')).toMatch(/position:\s*relative/);
    expect(getBaseDeclarations(rules, '.cam-thumb-stage')).toMatch(/position:\s*relative/);
    expect(getBaseDeclarations(rules, '.overview-toolbar-fusion-stat')).toMatch(
      /min-inline-size:\s*calc\(/,
    );

    cam.latest_result!.high_ambiguity_warning = true;
    const snap = makeSnapshot([cam]);
    snap.fusion.disagreement_alert = true;
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snap, 1000);
    const overviewHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: snap,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    const gridStageIdx = overviewHtml.indexOf('class="overview-grid-stage"');
    const overviewOverlayIdx = overviewHtml.indexOf('overview-alert-overlay');
    const thumbStageIdx = overviewHtml.indexOf('class="cam-thumb-stage"');
    const cardOverlayIdx = overviewHtml.indexOf('cam-card-alert-overlay');
    const metricsIdx = overviewHtml.indexOf('class="cam-card-metrics"');

    expect(overviewHtml.slice(0, gridStageIdx)).not.toContain('alert-banner');
    expect(overviewOverlayIdx).toBeGreaterThan(gridStageIdx);
    expect(cardOverlayIdx).toBeGreaterThan(thumbStageIdx);
    expect(cardOverlayIdx).toBeLessThan(metricsIdx);
    expect(overviewHtml).not.toContain('class="cam-card-alerts"');

    // 4. Camera switcher button stays fixed-width (no nested StatusBadge mounted on degraded status).
    cam.fps_degraded = true;
    const tuningHtml = renderTuning(snap, cam, store);
    const switchBtnMatch = tuningHtml.match(
      /<button[^>]*camera-stage-switch-btn[^>]*>[\s\S]*?<\/button>/,
    );
    expect(switchBtnMatch).not.toBeNull();
    expect(switchBtnMatch?.[0]).not.toContain('class="badge');
    expect(switchBtnMatch?.[0]).toContain('status-dot status-dot-');
  });

  it('reuses the exact fixed-width NT4 header slot for talOS IPC with zero vertical layout shift', () => {
    const cam = makeCamera();
    const talosSnap: AppSnapshot = {
      ...makeSnapshot([cam]),
      robot_transport: 'talos',
      nt4: null as unknown as AppSnapshot['nt4'],
      talos: {
        node_name: 'vision',
        connected: true,
        published_topics: ['/vision/state/front_left'],
        status_topic: '/vision/status',
        detections_topic: '/vision/event/detections',
        frames_published: 99,
        last_publish_age_ms: 11,
        sim_mode: true,
        sim_pose_active: true,
        sim_occlusion_active: true,
        use_imu_prior: false,
        imu_yaw_topic: '',
      },
    };

    const talosHeaderHtml = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot: talosSnap,
        connectionState: 'connected',
        transportMode: 'live',
        lastUpdateLocalMs: 950,
        activePage: 'overview',
        selectedCameraName: cam.name,
        lastError: null,
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => {},
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );

    // Same fixed-width transport cell and badge classes as NT4 mode, and no data-severity wrap trigger
    const transportCellMatch = talosHeaderHtml.match(
      /<div class="trust-cell trust-cell-nt4"[^>]*>/,
    );
    expect(transportCellMatch).not.toBeNull();
    expect(transportCellMatch?.[0]).not.toContain('data-severity=');
    expect(talosHeaderHtml).toContain('class="badge badge-ok trust-badge-nt4"');
    expect(talosHeaderHtml).toContain('trust-nt4-addr');
    expect(talosHeaderHtml).toContain('class="badge badge-ok trust-badge-clock"');
    expect(talosHeaderHtml).toContain('>Host Monotonic<');

    // Topic list wraps long IPC paths cleanly without causing horizontal overflow
    const topicItem = getBaseDeclarations(rules, '.talos-topic-item');
    expect(topicItem).toMatch(/overflow-wrap:\s*anywhere/);
    expect(topicItem).toMatch(/font-size:\s*var\(--text-sm\)/);
  });

  it('prevents calibration buttons, global error toasts, and live feedback blocks from shifting during active calibration', () => {
    // 1. Out-of-flow global error toast keeps header height (--header-height) and camera workspace constant.
    const trustHeader = getBaseDeclarations(rules, '.trust-header');
    expect(trustHeader).toMatch(/position:\s*relative/);

    const errorToast = getBaseDeclarations(rules, '.global-error-toast');
    expect(errorToast).toMatch(/position:\s*absolute/);

    const modalDialog = getBaseDeclarations(rules, 'dialog:modal');
    expect(modalDialog).toMatch(/overscroll-behavior:\s*contain/);
    const modalBackdrop = getBaseDeclarations(rules, 'dialog::backdrop');
    expect(modalBackdrop).toMatch(/overscroll-behavior:\s*contain/);

    // 2. Active tabpanel stretches to full drawer height so sticky footer stays flush at the bottom edge.
    const activeTabPanel = getBaseDeclarations(
      rules,
      ".tuning-drawer-body > [role='tabpanel']:not([hidden])",
    );
    expect(activeTabPanel).toMatch(/display:\s*flex/);
    expect(activeTabPanel).toMatch(/flex-direction:\s*column/);
    expect(activeTabPanel).toMatch(/flex:\s*1\s+0\s+auto/);

    const drawerTabpanelInner = getBaseDeclarations(rules, '.tuning-drawer-body .tabpanel-inner');
    expect(drawerTabpanelInner).toMatch(/flex:\s*1\s+0\s+auto/);

    // 3. Active-session footer keeps Auto-Capture switch, reserved status slot, full-width Capture, and 2-col Solve/Cancel pinned with zero vertical/horizontal shift.
    const footerStatus = getBaseDeclarations(rules, '.cal-footer-status');
    expect(footerStatus).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(footerStatus).toMatch(/contain:\s*layout\s+style/);

    const captureBtn = getBaseDeclarations(rules, '.cal-btn-capture');
    expect(captureBtn).toMatch(/inline-size:\s*100%/);
    expect(captureBtn).toMatch(/font-weight:\s*600/);

    const secondaryActions = getBaseDeclarations(rules, '.cal-secondary-actions');
    expect(secondaryActions).toMatch(/display:\s*grid/);
    expect(secondaryActions).toMatch(/grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/);

    const secondaryBtn = getBaseDeclarations(rules, '.cal-secondary-actions > .btn');
    expect(secondaryBtn).toMatch(/inline-size:\s*100%/);
    expect(secondaryBtn).toMatch(/font-weight:\s*600/);

    const btnSlot = getBaseDeclarations(rules, '.cal-btn-slot');
    expect(btnSlot).toMatch(/inline-size:\s*14px/);
    expect(btnSlot).toMatch(/block-size:\s*14px/);

    const footerBtnActive = getBaseDeclarations(
      rules,
      '.cal-session-footer .btn:active:not(:disabled)',
    );
    expect(footerBtnActive).toMatch(/transform:\s*none/);

    const switchState = getBaseDeclarations(rules, '.cal-switch-state');
    expect(switchState).toMatch(/min-inline-size:\s*3ch/);

    const narrowSessionFooter = rules
      .filter(
        (r) =>
          r.selector === '.drawer-sticky-footer.cal-session-footer' &&
          r.atContext.some((c) => c.includes('max-width: 1099px')),
      )
      .map((r) => r.body)
      .join('\n');
    expect(narrowSessionFooter).toMatch(/position:\s*sticky/);
    expect(narrowSessionFooter).toMatch(/inset-block-end:\s*0/);

    // 4. Compact detection row, single instruction block, progress meta, and side-by-side coverage/checklist have fixed non-reflowing geometry.
    const calSessionHeader = getBaseDeclarations(rules, '.cal-session-header');
    expect(calSessionHeader).toMatch(/flex-wrap:\s*nowrap/);

    const calDetectRow = getBaseDeclarations(rules, '.cal-detect-row');
    expect(calDetectRow).toMatch(/flex-wrap:\s*nowrap/);
    expect(calDetectRow).toMatch(/contain:\s*layout\s+style/);

    const calDetectMetric = getBaseDeclarations(rules, '.cal-detect-metric');
    expect(calDetectMetric).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(calDetectMetric).toMatch(/min-inline-size:\s*\d+ch/);

    const calInstruction = getBaseDeclarations(rules, '.cal-instruction');
    expect(calInstruction).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(calInstruction).toMatch(/contain:\s*layout\s+style/);

    const calSampleCount = getBaseDeclarations(rules, '.cal-sample-count');
    expect(calSampleCount).toMatch(/white-space:\s*nowrap/);
    expect(calSampleCount).toMatch(/font-variant-numeric:\s*tabular-nums/);

    const calProgressMeta = getBaseDeclarations(rules, '.cal-progress-meta');
    expect(calProgressMeta).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(calProgressMeta).toMatch(/contain:\s*layout\s+style/);

    const calCoverageRow = getBaseDeclarations(rules, '.cal-coverage-row');
    expect(calCoverageRow).toMatch(/display:\s*grid/);
    expect(calCoverageRow).toMatch(/grid-template-columns:\s*132px\s+minmax\(0,\s*1fr\)/);

    // 5. Snapshot Delete button and board preset buttons keep fixed inline widths across state/label changes.
    const calDeleteBtn = getBaseDeclarations(rules, '.cal-delete-btn');
    expect(calDeleteBtn).toMatch(/min-inline-size:\s*calc\([^)]*ch/);

    const calPresetList = getBaseDeclarations(rules, '.cal-preset-list');
    expect(calPresetList).toMatch(/display:\s*grid/);
    expect(calPresetList).toMatch(/grid-template-columns:\s*minmax\(0,\s*1fr\)/);

    const calPresetBtn = getBaseDeclarations(rules, '.cal-preset-list > .btn');
    expect(calPresetBtn).toMatch(/inline-size:\s*100%/);

    // 6. CameraTuningView suppresses non-critical pose warnings during active calibration while preserving critical camera faults.
    const calCam = makeCamera({
      calibrated_for_resolution: false,
      extrinsics_valid: false,
      calibration_session: {
        active: true,
        resolution_key: '1280x720',
        samples_captured: 2,
        min_samples: 12,
        coverage_grid: [1, 1, 0, 0, 0, 0, 0, 0, 0],
        scale_buckets: {near: 1, mid: 1, far: 0},
        skew_diversity_ok: false,
        ready_to_solve: false,
        guidance: '',
        last_reproj_error_px: null,
        last_quality_label: null,
        error: null,
      },
    });
    calCam.latest_result!.unknown_tag_ids = [99];
    calCam.latest_result!.high_ambiguity_warning = true;
    const calSnap = makeSnapshot([calCam]);
    const calStore = createVisionStore({initialMode: 'live'});
    calStore.applySnapshot(calSnap, 1000);

    const activeCalHtml = renderTuning(calSnap, calCam, calStore);
    expect(activeCalHtml).not.toContain('viewport-alert-overlay');

    // Critical stale/disconnected fault MUST immediately show in viewport overlay even while calibrating
    calCam.status = 'stale';
    calCam.frame_age_ms = 1400;
    calStore.applySnapshot(calSnap, 1100);
    const activeCalStaleHtml = renderTuning(calSnap, calCam, calStore);
    expect(activeCalStaleHtml).toContain('viewport-alert-overlay');
    expect(activeCalStaleHtml).toContain('Stream Stale / Frozen');

    // 7. TrustSafetyHeader renders global lastError as out-of-flow .global-error-toast
    const toastHeaderHtml = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot: calSnap,
        connectionState: 'connected',
        transportMode: 'live',
        lastUpdateLocalMs: 1000,
        activePage: 'camera',
        selectedCameraName: calCam.name,
        lastError: 'Match Lock active',
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => {},
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );
    expect(toastHeaderHtml).toContain('class="global-error-toast"');
    expect(toastHeaderHtml).toContain('Match Lock active');
  });

  it('prevents PipelinesTab footer buttons, upload status, and live stage telemetry strips from shifting', () => {
    const pipeFooterStatus = getBaseDeclarations(rules, '.pipe-footer-status');
    expect(pipeFooterStatus).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(pipeFooterStatus).toMatch(/contain:\s*layout\s+style/);
    expect(pipeFooterStatus).toMatch(/overflow:\s*hidden/);

    const pipeUploadStatus = getBaseDeclarations(rules, '.pipe-upload-status');
    expect(pipeUploadStatus).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(pipeUploadStatus).toMatch(/contain:\s*layout\s+style/);
    expect(pipeUploadStatus).toMatch(/white-space:\s*nowrap/);

    const pipeTelemetry = getBaseDeclarations(rules, '.pipe-stage-telemetry');
    expect(pipeTelemetry).toMatch(/flex-wrap:\s*nowrap/);
    expect(pipeTelemetry).toMatch(/contain:\s*layout\s+style/);
    expect(pipeTelemetry).toMatch(/font-variant-numeric:\s*tabular-nums/);

    for (const telSlot of [
      '.pipe-tel-mode',
      '.pipe-tel-fps',
      '.pipe-tel-latency',
      '.pipe-tel-lag',
      '.pipe-tel-out',
    ]) {
      const decls = getBaseDeclarations(rules, telSlot);
      expect(decls, `${telSlot} must reserve fixed ch width`).toMatch(/min-inline-size:\s*\d+ch/);
      expect(decls, `${telSlot} must stay single-line`).toMatch(/white-space:\s*nowrap/);
    }

    const pipeFooterActive = getBaseDeclarations(
      rules,
      '.pipe-sticky-footer .btn:active:not(:disabled)',
    );
    expect(pipeFooterActive).toMatch(/transform:\s*none/);

    const pipeFooterBtn = getBaseDeclarations(rules, '.pipe-footer-actions > .btn');
    expect(pipeFooterBtn).toMatch(/inline-size:\s*100%/);
    expect(pipeFooterBtn).toMatch(/font-weight:\s*600/);

    const catalogRow = getBaseDeclarations(rules, '.pipe-catalog-row');
    expect(catalogRow).toMatch(/flex-wrap:\s*nowrap/);
    expect(catalogRow).toMatch(/contain:\s*layout\s+style/);

    const catalogProgressBtn = getBaseDeclarations(rules, '.pipe-catalog-progress-btn');
    expect(catalogProgressBtn).toMatch(/min-inline-size:\s*\d+ch/);
    expect(catalogProgressBtn).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(catalogProgressBtn).toMatch(/white-space:\s*nowrap/);

    const apriltagPoseBar = getBaseDeclarations(rules, '.pipe-apriltag-pose-bar');
    expect(apriltagPoseBar).toMatch(/contain:\s*layout\s+style/);
  });

  it('prevents conditional Field & Fusion SLAM toolbar, 3D overlays, and settings status from causing layout shift', () => {
    const scaleBadge = getBaseDeclarations(rules, '.slam-scale-badge');
    expect(scaleBadge).toMatch(/min-inline-size:\s*min\(\s*calc\([^)]*ch/);

    const viewport3d = getBaseDeclarations(rules, '.slam-viewport-3d');
    expect(viewport3d).toMatch(/position:\s*relative/);
    expect(viewport3d).toMatch(/inline-size:\s*100%/);
    expect(viewport3d).toMatch(/block-size:\s*100%/);

    const overlayTop = getBaseDeclarations(rules, '.slam-3d-overlay-top');
    expect(overlayTop).toMatch(/position:\s*absolute/);

    const overlayBottom = getBaseDeclarations(rules, '.slam-3d-overlay-bottom');
    expect(overlayBottom).toMatch(/position:\s*absolute/);
    expect(overlayBottom).toMatch(/font-variant-numeric:\s*tabular-nums/);

    const settingsStatus = getBaseDeclarations(rules, '.slam-settings-status');
    expect(settingsStatus).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(settingsStatus).toMatch(/contain:\s*layout\s+style/);
    expect(settingsStatus).toMatch(/white-space:\s*nowrap/);

    const statCell = getBaseDeclarations(rules, '.slam-stat-cell');
    expect(statCell).toMatch(/contain:\s*layout\s+style/);

    const statVal = getBaseDeclarations(rules, '.slam-stat-val');
    expect(statVal).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(statVal).toMatch(/white-space:\s*nowrap/);

    const slamSelect = getBaseDeclarations(rules, '.slam-3d-select');
    expect(slamSelect).toMatch(/padding:\s*0\s+24px\s+0\s+8px/);

    const slamToggle = getBaseDeclarations(rules, '.slam-3d-toggle');
    expect(slamToggle).toMatch(/white-space:\s*nowrap/);

    const slamStatSub = getBaseDeclarations(rules, '.slam-stat-sub');
    expect(slamStatSub).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(slamStatSub).toMatch(/white-space:\s*nowrap/);

    const field3dStatus = getBaseDeclarations(rules, '.field-3d-status');
    expect(field3dStatus).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(field3dStatus).toMatch(/contain:\s*layout\s+style/);
    expect(field3dStatus).toMatch(/white-space:\s*nowrap/);
  });

  it('prevents Match Video Recorder controls, timers, transport bar, and telemetry HUD from shifting layout', () => {
    const statusCell = getBaseDeclarations(rules, '.match-status-cell');
    expect(statusCell).toMatch(/contain:\s*layout\s+style/);

    const toggleBtn = getBaseDeclarations(rules, '.match-rec-toggle-btn');
    expect(toggleBtn).toMatch(/min-inline-size:\s*\d+ch/);
    expect(toggleBtn).toMatch(/white-space:\s*nowrap/);
    expect(toggleBtn).toMatch(/font-variant-numeric:\s*tabular-nums/);

    const elapsed = getBaseDeclarations(rules, '.match-rec-elapsed');
    expect(elapsed).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(elapsed).toMatch(/white-space:\s*nowrap/);

    const feedback = getBaseDeclarations(rules, '.match-rec-feedback');
    expect(feedback).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(feedback).toMatch(/contain:\s*layout\s+style/);
    expect(feedback).toMatch(/white-space:\s*nowrap/);

    const settingsStatus = getBaseDeclarations(rules, '.match-settings-status');
    expect(settingsStatus).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(settingsStatus).toMatch(/contain:\s*layout\s+style/);
    expect(settingsStatus).toMatch(/white-space:\s*nowrap/);

    const transportBar = getBaseDeclarations(rules, '.match-transport-bar');
    expect(transportBar).toMatch(/contain:\s*layout\s+style/);

    const clockReadout = getBaseDeclarations(rules, '.match-clock-readout');
    expect(clockReadout).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(clockReadout).toMatch(/min-inline-size:\s*\d+ch/);
    expect(clockReadout).toMatch(/white-space:\s*nowrap/);

    const hudKpi = getBaseDeclarations(rules, '.match-hud-kpi');
    expect(hudKpi).toMatch(/contain:\s*layout\s+style/);

    const navRecDot = getBaseDeclarations(rules, '.nav-rec-dot');
    expect(navRecDot).toMatch(/position:\s*absolute/);

    const navRecLabel = getBaseDeclarations(rules, '.nav-recordings-label');
    expect(navRecLabel).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(navRecLabel).toMatch(/white-space:\s*nowrap/);

    const videoOverlay = getBaseDeclarations(rules, '.match-video-overlay');
    expect(videoOverlay).toMatch(/position:\s*absolute/);
    expect(videoOverlay).toMatch(/pointer-events:\s*none/);

    const overlayBar = getBaseDeclarations(rules, '.match-overlay-bar');
    expect(overlayBar).toMatch(/contain:\s*layout\s+style/);

    const overlayStatus = getBaseDeclarations(rules, '.match-overlay-status');
    expect(overlayStatus).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(overlayStatus).toMatch(/white-space:\s*nowrap/);
    expect(overlayStatus).toMatch(/min-inline-size:\s*\d+ch/);

    const recTabBtn = getBaseDeclarations(rules, '.recordings-mode-tabs .tab-btn');
    expect(recTabBtn).toMatch(/display:\s*inline-flex/);
    expect(recTabBtn).toMatch(/align-items:\s*center/);
    expect(recTabBtn).toMatch(/white-space:\s*nowrap/);
  });

  it('keeps top bar positions static across Match View, all other pages, Save states, and Match Lock toggles', () => {
    // 1. Permanent scrollbar gutter keeps viewport width identical between tall views and viewport-height Match View.
    const htmlRule = getBaseDeclarations(rules, 'html');
    expect(htmlRule).toMatch(/scrollbar-gutter:\s*stable/);

    // 2. Row 1 decouples .primary-nav from .header-controls via a 3-track grid (never space-between centering).
    const topRow = getBaseDeclarations(rules, '.header-top-row');
    expect(topRow).toMatch(/display:\s*grid/);
    expect(topRow).toMatch(/grid-template-columns:\s*auto\s+minmax\(0,\s*1fr\)\s+auto/);
    expect(topRow).not.toMatch(/justify-content:\s*space-between/);

    const primaryNav = getBaseDeclarations(rules, '.primary-nav');
    expect(primaryNav).toMatch(/justify-content:\s*flex-start/);

    const narrowTopRow = rules
      .filter(
        (r) =>
          r.selector === '.header-top-row' &&
          r.atContext.some((c) => c.includes('max-width: 960px')),
      )
      .map((r) => r.body)
      .join('\n');
    expect(narrowTopRow).toMatch(/grid-template-columns:\s*auto\s+minmax\(0,\s*1fr\)/);

    const narrowPrimaryNav = rules
      .filter(
        (r) =>
          r.selector === '.primary-nav' &&
          r.atContext.some((c) => c.includes('max-width: 960px')),
      )
      .map((r) => r.body)
      .join('\n');
    expect(narrowPrimaryNav).toMatch(/grid-column:\s*1\s*\/\s*-1/);

    // 3. Nav tabs keep constant font-weight across active/inactive states so clicking a tab causes 0px width shift.
    const navBtn = getBaseDeclarations(rules, '.nav-btn');
    expect(navBtn).toMatch(/font-weight:\s*500/);
    const navBtnActive = getBaseDeclarations(rules, '.nav-btn-active');
    expect(navBtnActive).not.toMatch(/font-weight:/);

    const narrowRecLabel = rules
      .filter(
        (r) =>
          r.selector === '.nav-recordings-label' &&
          r.atContext.some((c) => c.includes('max-width: 1199px')),
      )
      .map((r) => r.body)
      .join('\n');
    expect(narrowRecLabel).toMatch(/display:\s*none/);

    // 4. Fixed-geometry Save slot and Match Lock button keep Row 1 utility controls locked in place.
    const saveSlot = getBaseDeclarations(rules, '.header-save-slot');
    const saveSlotWidthMatch = saveSlot.match(/(?:^|\s)inline-size:\s*(\d+)px/);
    expect(saveSlotWidthMatch).not.toBeNull();
    expect(Number(saveSlotWidthMatch?.[1] ?? 0)).toBeGreaterThanOrEqual(96);
    expect(saveSlot).toMatch(/(?:^|\s)block-size:\s*30px/);
    expect(saveSlot).toMatch(/contain:\s*layout\s+style/);

    for (const saveInnerSel of ['.btn-save', '.header-save-status']) {
      const decls = getBaseDeclarations(rules, saveInnerSel);
      expect(decls, `${saveInnerSel} must fill .header-save-slot width`).toMatch(/inline-size:\s*100%/);
      expect(decls, `${saveInnerSel} must fill .header-save-slot height`).toMatch(/block-size:\s*100%/);
    }

    const matchLockBtn = getBaseDeclarations(rules, '.match-lock-btn');
    const lockWidthMatch = matchLockBtn.match(/(?:^|\s)inline-size:\s*(\d+)px/);
    expect(lockWidthMatch).not.toBeNull();
    expect(Number(lockWidthMatch?.[1] ?? 0)).toBeGreaterThanOrEqual(150);
    expect(matchLockBtn).toMatch(/(?:^|\s)block-size:\s*30px/);
    expect(matchLockBtn).toMatch(/contain:\s*layout\s+style/);

    // 5. Global banner height stays constant whether Clear Fault button is shown or omitted on Match View.
    const globalBanner = getBaseDeclarations(rules, '.global-banner');
    const bannerMinHeightMatch = globalBanner.match(/min-block-size:\s*(\d+)px/);
    expect(bannerMinHeightMatch).not.toBeNull();
    expect(Number(bannerMinHeightMatch?.[1] ?? 0)).toBeGreaterThanOrEqual(31);

    // 6. Rendered TrustSafetyHeader reserves .header-save-slot on Match View (non-interactive) and keeps Row 2 identical across pages.
    vi.spyOn(performance, 'now').mockReturnValue(1000);
    try {
      const cam = makeCamera();
      const renderHeaderFor = (
        activePage: 'overview' | 'match' | 'camera' | 'field' | 'recordings' | 'setup',
        unsavedChanges: boolean,
        matchLock: boolean,
      ) => {
        const snap = makeSnapshot([cam]);
        snap.unsaved_changes = unsavedChanges;
        snap.match_lock = matchLock;
        return renderToStaticMarkup(
          createElement(TrustSafetyHeader, {
            snapshot: snap,
            connectionState: 'connected',
            transportMode: 'live',
            lastUpdateLocalMs: 950,
            serverHost: '10.56.87.11:5805',
            activePage,
            selectedCameraName: cam.name,
            lastError: null,
            saving: false,
            onSelectPage: () => {},
            onSwitchTransport: () => {},
            onToggleMatchLock: async () => {},
            onSaveConfig: async () => {},
            onTriggerFault: async () => {},
            onDismissError: () => {},
          }),
        );
      };

      const overviewClean = renderHeaderFor('overview', false, false);
      const matchClean = renderHeaderFor('match', false, false);
      const matchDirty = renderHeaderFor('match', true, false);
      const matchLocked = renderHeaderFor('match', false, true);

      for (const page of ['overview', 'match', 'camera', 'field', 'recordings', 'setup'] as const) {
        const html = renderHeaderFor(page, false, false);
        expect(html, `${page} must always reserve .header-save-slot`).toContain('class="header-save-slot"');
        expect(html, `${page} must always render .trust-badge-persistence`).toContain('trust-badge-persistence');
      }

      // Match View keeps Save slot non-interactive (no <button class="btn-save">) while preserving exact box geometry.
      expect(overviewClean).toContain('class="btn-save btn-save-clean"');
      expect(matchClean).not.toContain('btn-save');
      expect(matchClean).toContain('class="header-save-status header-save-status-clean"');
      expect(matchClean).toContain('>Saved<');
      expect(matchDirty).not.toContain('btn-save');
      expect(matchDirty).toContain('class="header-save-status header-save-status-dirty"');
      expect(matchDirty).toContain('>Unsaved<');
      expect(matchLocked).toContain('MATCH LOCK: ON');

      // Row 2 (.trust-strip) HTML is strictly identical between Overview and Match View.
      const extractTrustStrip = (html: string) => {
        const match = html.match(/<div class="trust-strip"[\s\S]*?<\/button><\/div>/);
        return match?.[0] ?? '';
      };
      expect(extractTrustStrip(matchClean)).not.toBe('');
      expect(extractTrustStrip(matchClean)).toBe(extractTrustStrip(overviewClean));
    } finally {
      vi.restoreAllMocks();
    }
  });

  it('reserves fixed layout slots for NT4 Server Host hint and ConnectingState error diagnostics', () => {
    const nt4HostHint = getBaseDeclarations(rules, '.nt4-host-hint');
    expect(nt4HostHint).toMatch(/(?:^|\s)block-size:\s*calc\(/);
    expect(nt4HostHint).toMatch(/overflow:\s*hidden/);
    expect(nt4HostHint).toMatch(/contain:\s*layout\s+style/);

    const connectingSlot = getBaseDeclarations(rules, '.connecting-error-slot');
    expect(connectingSlot).toMatch(/min-block-size:\s*\d+px/);
    expect(connectingSlot).toMatch(/contain:\s*layout\s+style/);

    const savedToolbar = getBaseDeclarations(rules, '.saved-cameras-toolbar');
    expect(savedToolbar).toMatch(/contain:\s*layout\s+style/);

    const clearOfflineBtn = getBaseDeclarations(rules, '.saved-cameras-clear-btn');
    expect(clearOfflineBtn).toMatch(/min-inline-size:\s*\d+ch/);
    expect(clearOfflineBtn).toMatch(/white-space:\s*nowrap/);

    const fieldOfflineNotice = getBaseDeclarations(rules, '.field-offline-notice');
    expect(fieldOfflineNotice).toMatch(/contain:\s*layout\s+style/);

    const latStrip = getBaseDeclarations(rules, '.latency-cal-live-strip');
    expect(latStrip).toMatch(/flex-wrap:\s*nowrap/);
    expect(latStrip).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(latStrip).toMatch(/contain:\s*layout\s+style/);

    const latResultSlot = getBaseDeclarations(rules, '.latency-cal-result-slot');
    expect(latResultSlot).toMatch(/min-block-size:\s*\d+px/);
    expect(latResultSlot).toMatch(/contain:\s*layout\s+style/);

    const quarantineClearBtn = getBaseDeclarations(rules, '.quarantine-clear-btn');
    expect(quarantineClearBtn).toMatch(/white-space:\s*nowrap/);
    expect(quarantineClearBtn).toMatch(/min-inline-size:\s*\d+ch/);

    const fmsShedBadge = getBaseDeclarations(rules, '.fms-shed-badge');
    expect(fmsShedBadge).toMatch(/white-space:\s*nowrap/);

    const fmsPolicySelect = getBaseDeclarations(rules, '.fms-policy-select');
    expect(fmsPolicySelect).toMatch(/block-size:\s*\d+px/);
    expect(fmsPolicySelect).toMatch(/contain:\s*layout\s+style/);

    const fusionPerfStrip = getBaseDeclarations(rules, '.field-fusion-perf-strip');
    expect(fusionPerfStrip).toMatch(/grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/);
    expect(fusionPerfStrip).toMatch(/contain:\s*layout\s+style/);

    const fusionPerfItem = getBaseDeclarations(rules, '.field-fusion-perf-item');
    expect(fusionPerfItem).toMatch(/flex-direction:\s*column/);
    expect(fusionPerfItem).toMatch(/min-block-size:\s*\d+px/);
    expect(fusionPerfItem).toMatch(/white-space:\s*nowrap/);
    expect(fusionPerfItem).toMatch(/contain:\s*layout\s+style/);

    const fusionPerfVal = getBaseDeclarations(rules, '.field-fusion-perf-val');
    expect(fusionPerfVal).toMatch(/font-variant-numeric:\s*tabular-nums/);
    expect(fusionPerfVal).toMatch(/min-inline-size:\s*7ch/);

    const rebindRow = getBaseDeclarations(rules, '.saved-camera-rebind-row');
    expect(rebindRow).toMatch(/contain:\s*layout\s+style/);

    const rebindBtn = getBaseDeclarations(rules, '.saved-camera-rebind-btn');
    expect(rebindBtn).toMatch(/min-inline-size:\s*\d+ch/);
    expect(rebindBtn).toMatch(/white-space:\s*nowrap/);

    const swapBody = getBaseDeclarations(rules, '.swap-cameras-body');
    expect(swapBody).toMatch(/contain:\s*layout\s+style/);

    const swapSelect = getBaseDeclarations(
      rules,
      '.swap-camera-select-group .saved-camera-rebind-select',
    );
    expect(swapSelect).toMatch(/flex:\s*0\s+0\s+auto/);
    expect(swapSelect).toMatch(/inline-size:\s*100%/);
    expect(swapSelect).toMatch(/block-size:\s*30px/);

    const rebindFeedbackSlot = getBaseDeclarations(rules, '.rebind-feedback-slot');
    expect(rebindFeedbackSlot).toMatch(/min-block-size:\s*\d+px/);
    expect(rebindFeedbackSlot).toMatch(/contain:\s*layout\s+style/);
  });
});
