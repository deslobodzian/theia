import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import {ConfirmDeleteButton} from './components/ConfirmDeleteButton';
import {SetupTestingView} from './components/SetupTestingView';
import {TrustSafetyHeader} from './components/TrustSafetyHeader';
import {ReplayVisionTransport} from './mock/replayTransport';
import type {AppSnapshot, ConnectionState} from './types';

const noop = () => {};
const asyncNoop = async () => {};

function renderHeader(snapshot: AppSnapshot, connectionState: ConnectionState = 'connected') {
  return renderToStaticMarkup(
    createElement(TrustSafetyHeader, {
      snapshot,
      connectionState,
      transportMode: 'live',
      lastUpdateLocalMs: performance.now(),
      activePage: 'overview',
      selectedCameraName: null,
      lastError: null,
      saving: false,
      onSelectPage: noop,
      onSwitchTransport: noop,
      onToggleMatchLock: asyncNoop,
      onSaveConfig: asyncNoop,
      onTriggerFault: asyncNoop,
      onDismissError: noop,
    }),
  );
}

/** The always-visible line only, without the readings behind Diagnostics. */
function statusLine(html: string): string {
  const line = html.match(/<div class="trust-strip"[\s\S]*?<\/button><\/div>/)?.[0] ?? '';
  expect(line).not.toBe('');
  return line;
}

describe('Top bar status line', async () => {
  const healthy = await new ReplayVisionTransport().refreshState();

  it('shows the link and robot connection, and nothing else, while all is well', () => {
    const line = statusLine(renderHeader(healthy));
    expect(line).toContain('>Connected<');
    expect(line).toContain('>NT4 synced<');
    expect(line).not.toContain('Thermal');
    expect(line).not.toContain('Sync ');
  });

  it('names each fault without Diagnostics being opened', () => {
    const line = statusLine(
      renderHeader({
        ...healthy,
        nt4: {...healthy.nt4, connected: false},
        clock_sync: {...healthy.clock_sync, shared_clock: false, spread_ms: 81},
        system_health: {...healthy.system_health, thermal_state: 'Critical'},
      }),
    );
    expect(line).toContain('>NT4 offline<');
    expect(line).toContain('>Thermal Critical<');
    expect(line).toContain('>Sync 81 ms<');
    expect(line).toContain('Diagnostics (1)');
  });

  it('never calls a dropped link connected', () => {
    const line = statusLine(renderHeader(healthy, 'reconnecting'));
    expect(line).toContain('>Reconnecting<');
    expect(line).not.toContain('>Connected<');
  });
});

describe('Setup sections', () => {
  it('keeps every section mounted and shows one at a time', async () => {
    const html = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: await new ReplayVisionTransport().refreshState(),
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: asyncNoop,
        onExportConfig: asyncNoop,
        onOpenImport: noop,
        onRescanCameras: asyncNoop,
        onUpdateNt4: asyncNoop,
        onUpdateFusion: asyncNoop,
        onSetFieldLayout: asyncNoop,
        onSwitchTransport: noop,
        onTriggerFault: asyncNoop,
      }),
    );
    const panels = html.match(/<section[^>]*role="tabpanel"[^>]*>/g) ?? [];
    expect(panels).toHaveLength(4);
    expect(panels.filter((panel) => !panel.includes('hidden=""'))).toHaveLength(1);
    expect(html.match(/role="tab"[^>]*aria-selected="true"/g)).toHaveLength(1);
  });
});

describe('ConfirmDeleteButton', () => {
  it('does not offer the permanent delete until it is asked for', () => {
    const html = renderToStaticMarkup(
      createElement(ConfirmDeleteButton, {
        noun: 'Match',
        busy: false,
        disabled: false,
        onDelete: noop,
      }),
    );
    expect(html).toContain('Delete Match');
    expect(html).not.toContain('Delete permanently');
  });
});
