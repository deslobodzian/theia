import {describe, expect, it} from 'vitest';
import {
  generateAprilGridSvg,
  MAX_PRINTABLE_TAG_ID,
  printAprilGridSvg,
} from './aprilGridSvg';

describe('generateAprilGridSvg', () => {
  it('generates valid SVG for boards within tag36h11 IDs 0..79', () => {
    const svg = generateAprilGridSvg({
      board_type: 'aprilgrid',
      cols: 6,
      rows: 4,
      tag_size_m: 0.04,
      tag_spacing_ratio: 0.3,
      first_tag_id: 0,
    });
    expect(svg).toContain('data-tag-id="0"');
    expect(svg).toContain('data-tag-id="23"');
    expect(svg).not.toContain('data-tag-id="24"');

    const singleMax = generateAprilGridSvg({
      board_type: 'single_tag',
      cols: 1,
      rows: 1,
      tag_size_m: 0.1651,
      tag_spacing_ratio: 0,
      first_tag_id: MAX_PRINTABLE_TAG_ID,
    });
    expect(singleMax).toContain(`data-tag-id="${MAX_PRINTABLE_TAG_ID}"`);
  });

  it('refuses any board whose tag IDs exceed 79 instead of silently wrapping modulo 80', () => {
    expect(() =>
      generateAprilGridSvg({
        board_type: 'aprilgrid',
        cols: 10,
        rows: 10,
        tag_size_m: 0.04,
        tag_spacing_ratio: 0.3,
        first_tag_id: 0,
      }),
    ).toThrow(/0–79/);

    expect(() =>
      generateAprilGridSvg({
        board_type: 'aprilgrid',
        cols: 6,
        rows: 4,
        tag_size_m: 0.04,
        tag_spacing_ratio: 0.3,
        first_tag_id: 60,
      }),
    ).toThrow(/0–79/);

    expect(() =>
      generateAprilGridSvg({
        board_type: 'single_tag',
        cols: 1,
        rows: 1,
        tag_size_m: 0.1,
        tag_spacing_ratio: 0,
        first_tag_id: 80,
      }),
    ).toThrow(/0–79/);

    expect(() =>
      generateAprilGridSvg({
        board_type: 'single_tag',
        cols: 1,
        rows: 1,
        tag_size_m: 0.1,
        tag_spacing_ratio: 0,
        first_tag_id: -1,
      }),
    ).toThrow(/0–79/);
  });

  it('opens print window without noopener/noreferrer, writes SVG HTML, clears opener, and falls back to download when blocked', () => {
    const spec = {
      board_type: 'aprilgrid' as const,
      cols: 6,
      rows: 4,
      tag_size_m: 0.04,
      tag_spacing_ratio: 0.3,
      first_tag_id: 0,
    };

    let openArgs: unknown[] = [];
    let writtenHtml = '';
    let docOpened = false;
    let docClosed = false;
    const fakeWin = {
      opener: {sentinel: true} as unknown,
      document: {
        open() {
          docOpened = true;
        },
        write(html: string) {
          writtenHtml += html;
        },
        close() {
          docClosed = true;
        },
      },
    };

    const origWindow = globalThis.window;
    const origDocument = globalThis.document;
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;

    let downloadClicked = false;
    let downloadedName = '';

    try {
      (globalThis as unknown as {window: unknown}).window = {
        open(...args: unknown[]) {
          openArgs = args;
          const features = typeof args[2] === 'string' ? args[2] : '';
          if (/\b(?:noopener|noreferrer)\b/i.test(features)) {
            return null;
          }
          return fakeWin;
        },
      };
      (globalThis as unknown as {document: unknown}).document = {
        createElement() {
          return {
            href: '',
            set download(v: string) {
              downloadedName = v;
            },
            click() {
              downloadClicked = true;
            },
          };
        },
      };
      URL.createObjectURL = () => 'blob:mock-aprilgrid';
      URL.revokeObjectURL = () => {};

      expect(printAprilGridSvg(spec)).toBe(true);
      expect(openArgs[0]).toBe('');
      expect(openArgs[1]).toBe('_blank');
      expect(openArgs[2]).toBeUndefined();
      expect(docOpened).toBe(true);
      expect(docClosed).toBe(true);
      expect(fakeWin.opener).toBeNull();
      expect(writtenHtml).toContain('<svg');
      expect(writtenHtml).toContain('window.print()');
      expect(downloadClicked).toBe(false);

      // Popup blocked -> falls back to SVG download and returns false
      (globalThis as unknown as {window: unknown}).window = {
        open() {
          return null;
        },
      };
      expect(printAprilGridSvg(spec)).toBe(false);
      expect(downloadClicked).toBe(true);
      expect(downloadedName).toContain('frc-aprilgrid-tag36h11-6x4-40mm.svg');
    } finally {
      (globalThis as unknown as {window: unknown}).window = origWindow;
      (globalThis as unknown as {document: unknown}).document = origDocument;
      URL.createObjectURL = origCreateObjectURL;
      URL.revokeObjectURL = origRevokeObjectURL;
    }
  });
});
