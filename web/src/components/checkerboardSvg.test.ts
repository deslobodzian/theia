import {afterEach, describe, expect, it, vi} from 'vitest';
import {
  DEFAULT_CHECKERBOARD_COLS,
  DEFAULT_CHECKERBOARD_ROWS,
  DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
  MAX_CHECKERBOARD_DIM,
  MAX_CHECKERBOARD_SQUARE_SIZE_M,
  MIN_CHECKERBOARD_DIM,
  MIN_CHECKERBOARD_SQUARE_SIZE_M,
} from '../types';
import {
  buildCheckerboardPrintHtml,
  CHECKERBOARD_PAPER_PRESETS,
  CHECKERBOARD_PAPERS,
  checkCheckerboardPaperFit,
  escapeXml,
  generateCheckerboardSvg,
  PAPER_PRINTER_MARGIN_MM,
  printCheckerboardSvg,
  type CheckerboardPaperSize,
} from './checkerboardSvg';

interface ParsedRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

function parseBlackSquareRects(svg: string): ParsedRect[] {
  const rects: ParsedRect[] = [];
  const pattern =
    /<rect x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)" fill="#000000"\/>/g;
  for (const m of svg.matchAll(pattern)) {
    rects.push({
      x: Number(m[1]),
      y: Number(m[2]),
      width: Number(m[3]),
      height: Number(m[4]),
    });
  }
  return rects;
}

describe('checkCheckerboardPaperFit', () => {
  it('fits default 9x6 (24 mm -> 240x168 mm) and compact 8x5 (25 mm -> 225x150 mm) on BOTH US Letter and A4 landscape', () => {
    const defFit = checkCheckerboardPaperFit(
      {
        cols: DEFAULT_CHECKERBOARD_COLS,
        rows: DEFAULT_CHECKERBOARD_ROWS,
        square_size_m: DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
      },
      'letter',
    );
    expect(defFit.orientation).toBe('landscape');
    expect(defFit.squaresX).toBe(10);
    expect(defFit.squaresY).toBe(7);
    expect(defFit.innerCorners).toBe(54);
    expect(defFit.squareSizeMm).toBeCloseTo(24, 6);
    expect(defFit.boardWidthMm).toBeCloseTo(240, 6);
    expect(defFit.boardHeightMm).toBeCloseTo(168, 6);
    expect(defFit.pageWidthMm).toBe(CHECKERBOARD_PAPERS.letter.longMm);
    expect(defFit.pageHeightMm).toBe(CHECKERBOARD_PAPERS.letter.shortMm);
    expect(defFit.fitsSelectedPaper).toBe(true);
    expect(defFit.fitsLetter).toBe(true);
    expect(defFit.fitsA4).toBe(true);
    expect(defFit.fitsBothLetterAndA4).toBe(true);
    expect(defFit.recommendedMaxSquareSizeMm).toBeGreaterThanOrEqual(24);
    expect(defFit.recommendedMaxSquareSizeBothMm).toBeGreaterThanOrEqual(24);

    for (const preset of CHECKERBOARD_PAPER_PRESETS) {
      const fitLetter = checkCheckerboardPaperFit(
        {cols: preset.cols, rows: preset.rows, square_size_m: preset.squareSizeM},
        'letter',
      );
      const fitA4 = checkCheckerboardPaperFit(
        {cols: preset.cols, rows: preset.rows, square_size_m: preset.squareSizeM},
        'a4',
      );
      expect(fitLetter.fitsBothLetterAndA4, preset.label).toBe(true);
      expect(fitA4.fitsBothLetterAndA4, preset.label).toBe(true);
    }
  });

  it('distinguishes Letter-only vs oversized boards and computes a guaranteed-fitting recommendedMaxSquareSizeMm', () => {
    // 9x6 @ 25 mm = 250x175 mm -> fits US Letter landscape (max H 177.9 mm) but exceeds A4 landscape (max H 172.0 mm).
    const letterOnly = checkCheckerboardPaperFit(
      {cols: 9, rows: 6, square_size_m: 0.025},
      'a4',
    );
    expect(letterOnly.fitsLetter).toBe(true);
    expect(letterOnly.fitsA4).toBe(false);
    expect(letterOnly.fitsSelectedPaper).toBe(false);
    expect(letterOnly.fitsBothLetterAndA4).toBe(false);

    // Plugging recommendedMaxSquareSizeMm back in MUST fit cleanly on A4.
    const refitA4 = checkCheckerboardPaperFit(
      {cols: 9, rows: 6, square_size_m: letterOnly.recommendedMaxSquareSizeMm / 1000},
      'a4',
    );
    expect(refitA4.fitsA4).toBe(true);
    expect(refitA4.fitsSelectedPaper).toBe(true);

    // Oversized 9x6 @ 32 mm = 320x224 mm exceeds both US Letter and A4.
    for (const paper of ['letter', 'a4'] as const) {
      const over = checkCheckerboardPaperFit(
        {cols: 9, rows: 6, square_size_m: 0.032},
        paper,
      );
      expect(over.fitsLetter).toBe(false);
      expect(over.fitsA4).toBe(false);
      expect(over.fitsSelectedPaper).toBe(false);

      const refit = checkCheckerboardPaperFit(
        {cols: 9, rows: 6, square_size_m: over.recommendedMaxSquareSizeMm / 1000},
        paper,
      );
      expect(refit.fitsSelectedPaper).toBe(true);
    }
  });

  it('auto-selects portrait orientation for tall or square boards', () => {
    const tall = checkCheckerboardPaperFit(
      {cols: 6, rows: 9, square_size_m: 0.024},
      'letter',
    );
    expect(tall.orientation).toBe('portrait');
    expect(tall.pageWidthMm).toBe(CHECKERBOARD_PAPERS.letter.shortMm);
    expect(tall.pageHeightMm).toBe(CHECKERBOARD_PAPERS.letter.longMm);
    expect(tall.fitsBothLetterAndA4).toBe(true);

    const square = checkCheckerboardPaperFit(
      {cols: 6, rows: 6, square_size_m: 0.024},
      'a4',
    );
    expect(square.orientation).toBe('portrait');
    expect(square.fitsBothLetterAndA4).toBe(true);
  });
});

describe('generateCheckerboardSvg & buildCheckerboardPrintHtml', () => {
  it('draws exact non-overlapping black squares with exact 1:1 mm dimensions and white quiet margins', () => {
    for (const paper of ['letter', 'a4'] as const) {
      const svg = generateCheckerboardSvg({
        cols: 9,
        rows: 6,
        square_size_m: 0.024,
        paper,
      });

      const pageW = CHECKERBOARD_PAPERS[paper].longMm;
      const pageH = CHECKERBOARD_PAPERS[paper].shortMm;
      expect(svg).toContain(`width="${pageW}mm" height="${pageH}mm"`);
      expect(svg).toContain(`viewBox="0 0 ${pageW} ${pageH}"`);
      expect(svg).toContain('data-checkerboard-squares="10x7"');
      expect(svg).toContain('data-inner-corners="9x6"');
      expect(svg).toContain('data-square-mm="24"');

      const rects = parseBlackSquareRects(svg);
      // 10x7 = 70 squares -> ceil(70/2) = 35 black squares
      expect(rects).toHaveLength(35);

      // Every square has exact 24x24 mm dimensions (zero corner overlap inflation).
      for (const rect of rects) {
        expect(rect.width).toBe(24);
        expect(rect.height).toBe(24);
      }

      // Verify exact overall board span (240x168 mm) and quiet margins >= printer margin.
      const minX = Math.min(...rects.map((r) => r.x));
      const maxX = Math.max(...rects.map((r) => r.x + r.width));
      const minY = Math.min(...rects.map((r) => r.y));
      const maxY = Math.max(...rects.map((r) => r.y + r.height));
      expect(maxX - minX).toBeCloseTo(240, 6);
      expect(maxY - minY).toBeCloseTo(168, 6);
      expect(minX).toBeGreaterThanOrEqual(PAPER_PRINTER_MARGIN_MM);
      expect(pageW - maxX).toBeGreaterThanOrEqual(PAPER_PRINTER_MARGIN_MM);
      expect(minY).toBeGreaterThanOrEqual(PAPER_PRINTER_MARGIN_MM);
      expect(pageH - maxY).toBeGreaterThanOrEqual(PAPER_PRINTER_MARGIN_MM);

      // Verify strict non-overlap between every pair of black squares.
      for (let i = 0; i < rects.length; i++) {
        for (let j = i + 1; j < rects.length; j++) {
          const a = rects[i];
          const b = rects[j];
          const overlapX = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
          const overlapY = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
          expect(overlapX > 1e-6 && overlapY > 1e-6).toBe(false);
        }
      }
    }

    // Odd x odd square count: 4x4 inner corners -> 5x5 = 25 squares -> 13 black squares.
    const oddSvg = generateCheckerboardSvg({
      cols: 4,
      rows: 4,
      square_size_m: 0.02,
      paper: 'letter',
    });
    expect(parseBlackSquareRects(oddSvg)).toHaveLength(13);
  });

  it('includes a 100 mm verification ruler bar with 10 mm ticks, metadata, and 100% scale print note', () => {
    const svg = generateCheckerboardSvg({
      cols: 9,
      rows: 6,
      square_size_m: 0.024,
      paper: 'letter',
    });

    expect(svg).toContain('data-scale-bar-mm="100"');
    const barMatch = svg.match(
      /data-scale-bar-mm="100">\s*<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"/,
    );
    expect(barMatch).not.toBeNull();
    const x1 = Number(barMatch![1]);
    const y1 = Number(barMatch![2]);
    const x2 = Number(barMatch![3]);
    const y2 = Number(barMatch![4]);
    expect(x2 - x1).toBeCloseTo(100, 6);
    expect(y2).toBeCloseTo(y1, 6);

    // 100 mm bar with 10 mm tick intervals has 11 vertical ticks (0..100 inclusive).
    const scaleBarSection = svg.split('data-scale-bar-mm="100"')[1].split('</g>')[0];
    const lineCount = [...scaleBarSection.matchAll(/<line\b/g)].length;
    expect(lineCount).toBe(1 + 11); // 1 baseline + 11 ticks

    expect(svg).toContain('100 mm (3.94 in) SCALE CHECK');
    expect(svg).toContain(
      'Theia Checkerboard · 9×6 inner corners (10×7 squares) · 24.0 mm square',
    );
    expect(svg).toContain(
      'Print at 100% / Actual Size (disable Fit to Page). Measure the 100 mm bar with a ruler &amp; mount flat on rigid backing.',
    );
  });

  it('emits exact @page paper size & orientation CSS in the print wrapper with zero CDN URLs', () => {
    const letterLandscape = buildCheckerboardPrintHtml({
      cols: 9,
      rows: 6,
      square_size_m: 0.024,
      paper: 'letter',
    });
    expect(letterLandscape).toContain('@page{size:letter landscape;margin:0;}');

    const a4Landscape = buildCheckerboardPrintHtml({
      cols: 9,
      rows: 6,
      square_size_m: 0.024,
      paper: 'a4',
    });
    expect(a4Landscape).toContain('@page{size:a4 landscape;margin:0;}');

    const letterPortrait = buildCheckerboardPrintHtml({
      cols: 6,
      rows: 9,
      square_size_m: 0.024,
      paper: 'letter',
    });
    expect(letterPortrait).toContain('@page{size:letter portrait;margin:0;}');

    const a4Portrait = buildCheckerboardPrintHtml({
      cols: 6,
      rows: 9,
      square_size_m: 0.024,
      paper: 'a4',
    });
    expect(a4Portrait).toContain('@page{size:a4 portrait;margin:0;}');

    // Oversized pattern switches @page to explicit physical mm size so poster printing never clips.
    const oversized = buildCheckerboardPrintHtml({
      cols: 9,
      rows: 6,
      square_size_m: 0.04,
      paper: 'letter',
    });
    expect(oversized).toMatch(/@page\{size:416mm 318mm;margin:0;\}/);

    // Zero external CDN URLs (only the W3C SVG xmlns URI is allowed).
    for (const doc of [letterLandscape, a4Landscape, letterPortrait, a4Portrait, oversized]) {
      const urls = [...doc.matchAll(/https?:\/\/[^\s"'<>]+/gi)].map((m) => m[0]);
      expect(urls.every((u) => u === 'http://www.w3.org/2000/svg')).toBe(true);
    }
  });

  it('fails closed on out-of-range, fractional, non-finite, or unsupported paper inputs', () => {
    const invalidSpecs = [
      {cols: MIN_CHECKERBOARD_DIM - 1, rows: 6, square_size_m: 0.024},
      {cols: MAX_CHECKERBOARD_DIM + 1, rows: 6, square_size_m: 0.024},
      {cols: 6.5, rows: 6, square_size_m: 0.024},
      {cols: Number.NaN, rows: 6, square_size_m: 0.024},
      {cols: 9, rows: MIN_CHECKERBOARD_DIM - 1, square_size_m: 0.024},
      {cols: 9, rows: MAX_CHECKERBOARD_DIM + 1, square_size_m: 0.024},
      {cols: 9, rows: 6, square_size_m: MIN_CHECKERBOARD_SQUARE_SIZE_M - 0.001},
      {cols: 9, rows: 6, square_size_m: MAX_CHECKERBOARD_SQUARE_SIZE_M + 0.01},
      {cols: 9, rows: 6, square_size_m: Number.NaN},
      {cols: 9, rows: 6, square_size_m: Number.POSITIVE_INFINITY},
      {
        cols: 9,
        rows: 6,
        square_size_m: 0.024,
        paper: 'tabloid' as unknown as CheckerboardPaperSize,
      },
    ];

    for (const bad of invalidSpecs) {
      expect(() => checkCheckerboardPaperFit(bad)).toThrow();
      expect(() => generateCheckerboardSvg(bad)).toThrow();
      expect(() => buildCheckerboardPrintHtml(bad)).toThrow();
    }
  });

  it('escapes XML special characters safely and contains no unescaped ampersands in SVG text', () => {
    expect(escapeXml(`<tag attr="a&b">'x'</tag>`)).toBe(
      '&lt;tag attr=&quot;a&amp;b&quot;&gt;&#39;x&#39;&lt;/tag&gt;',
    );
    const svg = generateCheckerboardSvg({
      cols: 9,
      rows: 6,
      square_size_m: 0.024,
      paper: 'letter',
    });
    // No raw unescaped '&' outside valid XML entities (&amp;, &lt;, &gt;, &quot;, &#39;).
    expect(svg).not.toMatch(/&(?!amp;|lt;|gt;|quot;|#39;)/);
  });
});

describe('printCheckerboardSvg browser popup & fallback behavior', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('opens print tab without noopener/noreferrer, clears win.opener, writes @page HTML, and falls back to download only when blocked', () => {
    const spec = {cols: 9, rows: 6, square_size_m: 0.024, paper: 'letter' as const};

    const writtenChunks: string[] = [];
    const docOpen = vi.fn();
    const docWrite = vi.fn((chunk: string) => {
      writtenChunks.push(chunk);
    });
    const docClose = vi.fn();
    const fakeWin = {
      opener: {sentinel: true} as unknown,
      document: {
        open: docOpen,
        write: docWrite,
        close: docClose,
      },
    };
    const openSpy = vi.fn((_url?: string, _target?: string, features?: string) => {
      // Per HTML Living Standard, passing noopener/noreferrer causes window.open() to return null.
      if (features && /(noopener|noreferrer)/i.test(features)) {
        return null;
      }
      return fakeWin;
    });
    vi.stubGlobal('window', {open: openSpy});

    const printed = printCheckerboardSvg(spec);
    expect(printed).toBe(true);
    expect(openSpy).toHaveBeenCalledTimes(1);
    expect(openSpy).toHaveBeenCalledWith('', '_blank');
    expect(fakeWin.opener).toBeNull();
    expect(docOpen).toHaveBeenCalledTimes(1);
    expect(docWrite).toHaveBeenCalledTimes(1);
    expect(docClose).toHaveBeenCalledTimes(1);
    const writtenHtml = writtenChunks.join('');
    expect(writtenHtml).toContain('@page{size:letter landscape;margin:0;}');
    expect(writtenHtml).toContain('window.focus();window.print();');

    // Popup blocked (window.open returns null) -> falls back to SVG download and returns false.
    const blockedOpen = vi.fn(() => null);
    const anchor = {href: '', download: '', click: vi.fn()};
    const createElement = vi.fn(() => anchor);
    const createObjectURL = vi.fn(() => 'blob:checkerboard-test');
    const revokeObjectURL = vi.fn();
    vi.stubGlobal('window', {open: blockedOpen});
    vi.stubGlobal('document', {createElement});
    vi.stubGlobal('URL', {createObjectURL, revokeObjectURL});

    const fallbackResult = printCheckerboardSvg(spec);
    expect(fallbackResult).toBe(false);
    expect(blockedOpen).toHaveBeenCalledTimes(1);
    expect(createElement).toHaveBeenCalledWith('a');
    expect(anchor.download).toBe('theia-checkerboard-9x6-24mm-letter.svg');
    expect(anchor.click).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:checkerboard-test');
  });
});
