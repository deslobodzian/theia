import {afterEach, describe, expect, it, vi} from 'vitest';
import {
  MAX_CIRCLES_SPACING_M as WIRE_MAX_CIRCLES_SPACING_M,
} from '../types';
import {
  ASYMMETRIC_CIRCLES_PAPER_PRESETS,
  asymmetricCircleCenterOffsetMm,
  type AsymmetricCirclesSvgSpec,
  buildAsymmetricCirclesPrintHtml,
  checkAsymmetricCirclesPaperFit,
  CIRCLES_GRID_PAPERS,
  CIRCLES_PAPER_PRINTER_MARGIN_MM,
  CIRCLES_QUIET_GAP_MM,
  DEFAULT_ASYMMETRIC_CIRCLES_SPEC,
  escapeXml,
  generateAsymmetricCirclesSvg,
  MAX_CIRCLES_SPACING_M,
  printAsymmetricCirclesSvg,
} from './asymmetricCirclesSvg';

function assertZeroExternalUrls(content: string): void {
  const withoutSvgXmlns = content.replaceAll('http://www.w3.org/2000/svg', '');
  expect(withoutSvgXmlns).not.toMatch(/https?:\/\//i);
  expect(withoutSvgXmlns).not.toMatch(/@import/i);
  expect(withoutSvgXmlns).not.toMatch(/<link\b/i);
}

describe('asymmetricCirclesSvg', () => {
  it('fits the default 4x11 18mm/11mm grid (137x191mm) comfortably on BOTH US Letter and A4 portrait', () => {
    const letterFit = checkAsymmetricCirclesPaperFit(DEFAULT_ASYMMETRIC_CIRCLES_SPEC, 'letter');
    expect(letterFit.paperSize).toBe('letter');
    expect(letterFit.orientation).toBe('portrait');
    expect(letterFit.cols).toBe(4);
    expect(letterFit.rows).toBe(11);
    expect(letterFit.circleCount).toBe(44);
    expect(letterFit.spacingMm).toBeCloseTo(18.0, 6);
    expect(letterFit.diameterMm).toBeCloseTo(11.0, 6);
    expect(letterFit.diameterRatio).toBeCloseTo(11 / 18, 6);
    expect(letterFit.centerSpanWidthMm).toBeCloseTo(126.0, 6);
    expect(letterFit.centerSpanHeightMm).toBeCloseTo(180.0, 6);
    expect(letterFit.patternWidthMm).toBeCloseTo(137.0, 6);
    expect(letterFit.patternHeightMm).toBeCloseTo(191.0, 6);
    expect(letterFit.pageWidthMm).toBeCloseTo(CIRCLES_GRID_PAPERS.letter.shortMm, 6);
    expect(letterFit.pageHeightMm).toBeCloseTo(CIRCLES_GRID_PAPERS.letter.longMm, 6);
    expect(letterFit.fitsSelectedPaper).toBe(true);
    expect(letterFit.fitsLetter).toBe(true);
    expect(letterFit.fitsA4).toBe(true);
    expect(letterFit.fitsBothLetterAndA4).toBe(true);

    const a4Fit = checkAsymmetricCirclesPaperFit(DEFAULT_ASYMMETRIC_CIRCLES_SPEC, 'a4');
    expect(a4Fit.orientation).toBe('portrait');
    expect(a4Fit.pageWidthMm).toBeCloseTo(CIRCLES_GRID_PAPERS.a4.shortMm, 6);
    expect(a4Fit.pageHeightMm).toBeCloseTo(CIRCLES_GRID_PAPERS.a4.longMm, 6);
    expect(a4Fit.fitsSelectedPaper).toBe(true);
    expect(a4Fit.fitsBothLetterAndA4).toBe(true);

    // Omitting diameter_m computes the ~0.611x default diameter cleanly (11 mm at 18 mm spacing).
    const defaultDiaFit = checkAsymmetricCirclesPaperFit({
      cols: 4,
      rows: 11,
      spacing_m: 0.018,
    });
    expect(defaultDiaFit.diameterMm).toBeCloseTo(11.0, 6);
    expect(defaultDiaFit.patternWidthMm).toBeCloseTo(137.0, 6);
    expect(defaultDiaFit.patternHeightMm).toBeCloseTo(191.0, 6);

    // Every built-in normal-paper preset must fit BOTH US Letter and A4.
    for (const preset of ASYMMETRIC_CIRCLES_PAPER_PRESETS) {
      const fit = checkAsymmetricCirclesPaperFit({...preset, paper_size: 'letter'});
      expect(fit.fitsBothLetterAndA4).toBe(true);
    }
  });

  it('generates exact OpenCV CALIB_CB_ASYMMETRIC_GRID circle coordinates and 100mm scale bar', () => {
    const svg = generateAsymmetricCirclesSvg(DEFAULT_ASYMMETRIC_CIRCLES_SPEC);
    expect(svg).toContain('width="215.9mm" height="279.4mm" viewBox="0 0 215.9 279.4"');
    expect(svg).toContain('data-circles-grid="4x11"');
    expect(svg).toContain('data-circle-count="44"');
    expect(svg).toContain('data-spacing-mm="18"');
    expect(svg).toContain('data-diameter-mm="11"');
    expect(svg).toContain('data-scale-bar-mm="100"');
    expect(svg).toContain('100 mm (3.94 in) SCALE CHECK');
    expect(svg).toContain('Print at 100% / Actual Size');

    const circleMatches = [
      ...svg.matchAll(
        /<circle data-col="(\d+)" data-row="(\d+)" cx="([^"]+)" cy="([^"]+)" r="([^"]+)" fill="#000000"\/>/g,
      ),
    ];
    expect(circleMatches).toHaveLength(44);

    const parsed = circleMatches.map((m) => ({
      col: Number(m[1]),
      row: Number(m[2]),
      cx: Number(m[3]),
      cy: Number(m[4]),
      r: Number(m[5]),
    }));

    const origin = parsed[0];
    expect(origin.col).toBe(0);
    expect(origin.row).toBe(0);
    expect(origin.r).toBeCloseTo(5.5, 3);

    // Verify exact OpenCV formula: x = (2*c + (r%2))*spacingMm, y = r*spacingMm for every circle.
    let idx = 0;
    for (let r = 0; r < 11; r++) {
      for (let c = 0; c < 4; c++) {
        const pt = parsed[idx++];
        expect(pt.col).toBe(c);
        expect(pt.row).toBe(r);
        expect(pt.r).toBeCloseTo(5.5, 3);
        const expectedOffset = asymmetricCircleCenterOffsetMm(c, r, 18);
        expect(pt.cx - origin.cx).toBeCloseTo(expectedOffset.xMm, 2);
        expect(pt.cy - origin.cy).toBeCloseTo(expectedOffset.yMm, 2);
      }
    }

    // Verify outer bounding box across all circle edges is exact 137x191 mm
    // and stays well inside the printer quiet margins.
    const minEdgeX = Math.min(...parsed.map((p) => p.cx - p.r));
    const maxEdgeX = Math.max(...parsed.map((p) => p.cx + p.r));
    const minEdgeY = Math.min(...parsed.map((p) => p.cy - p.r));
    const maxEdgeY = Math.max(...parsed.map((p) => p.cy + p.r));
    expect(maxEdgeX - minEdgeX).toBeCloseTo(137.0, 2);
    expect(maxEdgeY - minEdgeY).toBeCloseTo(191.0, 2);
    expect(minEdgeX).toBeGreaterThanOrEqual(CIRCLES_PAPER_PRINTER_MARGIN_MM);
    expect(215.9 - maxEdgeX).toBeGreaterThanOrEqual(CIRCLES_PAPER_PRINTER_MARGIN_MM);
    expect(minEdgeY).toBeGreaterThanOrEqual(CIRCLES_PAPER_PRINTER_MARGIN_MM);

    // Verify 100 mm verification ruler sits at least CIRCLES_QUIET_GAP_MM below bottom circles.
    const barLine = svg.match(
      /<g data-scale-bar-mm="100">\n<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"/,
    );
    expect(barLine).not.toBeNull();
    expect(Number(barLine?.[3]) - Number(barLine?.[1])).toBeCloseTo(100, 3);
    expect(Number(barLine?.[2]) - maxEdgeY).toBeGreaterThanOrEqual(CIRCLES_QUIET_GAP_MM);

    assertZeroExternalUrls(svg);
  });

  it('auto-selects landscape vs portrait from physical dimensions and handles oversized grids', () => {
    // 4x5 has cols < rows, yet physical center span is 7*s wide vs 4*s tall -> landscape!
    const wideByStrides = checkAsymmetricCirclesPaperFit({
      cols: 4,
      rows: 5,
      spacing_m: 0.02,
      diameter_m: 0.012,
    });
    expect(wideByStrides.patternWidthMm).toBeGreaterThan(wideByStrides.patternHeightMm);
    expect(wideByStrides.orientation).toBe('landscape');
    expect(wideByStrides.fitsBothLetterAndA4).toBe(true);

    // Oversized 4x11 @ 30 mm spacing -> 228x318 mm exceeds both US Letter and A4.
    const oversizedSpec: AsymmetricCirclesSvgSpec = {
      cols: 4,
      rows: 11,
      spacing_m: 0.03,
      diameter_m: 0.018,
      paper_size: 'a4',
    };
    const oversized = checkAsymmetricCirclesPaperFit(oversizedSpec);
    expect(oversized.fitsSelectedPaper).toBe(false);
    expect(oversized.fitsLetter).toBe(false);
    expect(oversized.fitsA4).toBe(false);
    expect(oversized.fitsBothLetterAndA4).toBe(false);

    // Applying recommendedMaxSpacingBothMm at the same ratio must fit BOTH US Letter and A4.
    const recSpacingM = oversized.recommendedMaxSpacingBothMm / 1000;
    const resized = checkAsymmetricCirclesPaperFit({
      cols: 4,
      rows: 11,
      spacing_m: recSpacingM,
      diameter_m: recSpacingM * oversized.diameterRatio,
      paper_size: 'letter',
    });
    expect(resized.fitsBothLetterAndA4).toBe(true);
  });

  it('builds offline print HTML with exact @page orientation rules and zero external URLs', () => {
    const letterPortraitHtml = buildAsymmetricCirclesPrintHtml({
      ...DEFAULT_ASYMMETRIC_CIRCLES_SPEC,
      paper_size: 'letter',
    });
    expect(letterPortraitHtml).toContain('@page { size: letter portrait; margin: 0; }');
    expect(letterPortraitHtml).toContain('width:215.9mm;height:279.4mm;overflow:hidden;');
    assertZeroExternalUrls(letterPortraitHtml);

    const a4PortraitHtml = buildAsymmetricCirclesPrintHtml({
      ...DEFAULT_ASYMMETRIC_CIRCLES_SPEC,
      paper_size: 'a4',
    });
    expect(a4PortraitHtml).toContain('@page { size: a4 portrait; margin: 0; }');
    expect(a4PortraitHtml).toContain('width:210mm;height:297mm;overflow:hidden;');
    assertZeroExternalUrls(a4PortraitHtml);

    const landscapeHtml = buildAsymmetricCirclesPrintHtml({
      cols: 7,
      rows: 5,
      spacing_m: 0.018,
      diameter_m: 0.011,
      paper_size: 'letter',
    });
    expect(landscapeHtml).toContain('@page { size: letter landscape; margin: 0; }');
    assertZeroExternalUrls(landscapeHtml);

    const oversizedHtml = buildAsymmetricCirclesPrintHtml({
      cols: 4,
      rows: 11,
      spacing_m: 0.03,
      diameter_m: 0.018,
      paper_size: 'letter',
    });
    expect(oversizedHtml).toContain('@page { size: 244mm 360mm; margin: 0; }');
    assertZeroExternalUrls(oversizedHtml);

    expect(escapeXml(`<tag attr="x & 'y'">`)).toBe('&lt;tag attr=&quot;x &amp; &#39;y&#39;&quot;&gt;');
  });

  it('enforces exact diameter ratio bounds [0.25, 0.85] and fails closed on invalid inputs', () => {
    // Exact lower and upper diameter ratio boundaries must succeed cleanly.
    const minDia = checkAsymmetricCirclesPaperFit({
      cols: 4,
      rows: 11,
      spacing_m: 0.018,
      diameter_m: 0.018 * 0.25,
    });
    expect(minDia.diameterRatio).toBeCloseTo(0.25, 6);

    const maxDia = checkAsymmetricCirclesPaperFit({
      cols: 4,
      rows: 11,
      spacing_m: 0.018,
      diameter_m: 0.018 * 0.85,
    });
    expect(maxDia.diameterRatio).toBeCloseTo(0.85, 6);

    // Just outside [0.25, 0.85] * spacing_m must throw.
    expect(() =>
      generateAsymmetricCirclesSvg({
        cols: 4,
        rows: 11,
        spacing_m: 0.018,
        diameter_m: 0.018 * 0.24,
      }),
    ).toThrow(/diameter_m/);
    expect(() =>
      generateAsymmetricCirclesSvg({
        cols: 4,
        rows: 11,
        spacing_m: 0.018,
        diameter_m: 0.018 * 0.86,
      }),
    ).toThrow(/diameter_m/);
    expect(() =>
      generateAsymmetricCirclesSvg({
        cols: 4,
        rows: 11,
        spacing_m: 0.018,
        diameter_m: Number.NaN,
      }),
    ).toThrow(/diameter_m/);

    // Invalid cols, rows, spacing, and paper_size must throw.
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, cols: 2}),
    ).toThrow(/cols/);
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, cols: 16}),
    ).toThrow(/cols/);
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, cols: 4.5}),
    ).toThrow(/cols/);
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, rows: 2}),
    ).toThrow(/rows/);
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, rows: 21}),
    ).toThrow(/rows/);
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, spacing_m: 0.004}),
    ).toThrow(/spacing_m/);
    expect(() =>
      generateAsymmetricCirclesSvg({
        ...DEFAULT_ASYMMETRIC_CIRCLES_SPEC,
        spacing_m: 1.01,
        diameter_m: 0.6,
      }),
    ).toThrow(/spacing_m/);
    expect(() =>
      generateAsymmetricCirclesSvg({...DEFAULT_ASYMMETRIC_CIRCLES_SPEC, spacing_m: Number.POSITIVE_INFINITY}),
    ).toThrow(/spacing_m/);

    // Large-format spacings up to the 1.0 m wire ceiling (shared with web/src/types.ts)
    // must succeed without throwing and report fitsSelectedPaper=false.
    expect(MAX_CIRCLES_SPACING_M).toBe(WIRE_MAX_CIRCLES_SPACING_M);
    const largeSpacingSpec: AsymmetricCirclesSvgSpec = {
      cols: 4,
      rows: 5,
      spacing_m: 0.25,
      diameter_m: 0.15,
      paper_size: 'letter',
    };
    const largeFit = checkAsymmetricCirclesPaperFit(largeSpacingSpec, 'letter');
    expect(largeFit.fitsSelectedPaper).toBe(false);
    expect(generateAsymmetricCirclesSvg(largeSpacingSpec)).toContain('data-spacing-mm="250"');
    expect(
      generateAsymmetricCirclesSvg({
        ...largeSpacingSpec,
        spacing_m: 1.0,
        diameter_m: 0.6,
      }),
    ).toContain('data-spacing-mm="1000"');
    expect(() =>
      generateAsymmetricCirclesSvg({
        ...DEFAULT_ASYMMETRIC_CIRCLES_SPEC,
        paper_size: 'tabloid' as 'letter',
      }),
    ).toThrow(/Unsupported paper_size/);
  });

  it('opens a printable popup without noopener/noreferrer, severs opener, and falls back to download if blocked', () => {
    const written: string[] = [];
    const docOpen = vi.fn();
    const docWrite = vi.fn((chunk: string) => {
      written.push(chunk);
    });
    const docClose = vi.fn();
    const fakeWin: {
      opener: unknown;
      document: {open: typeof docOpen; write: typeof docWrite; close: typeof docClose};
    } = {
      opener: {origin: 'parent'},
      document: {open: docOpen, write: docWrite, close: docClose},
    };
    const openSpy = vi.fn().mockReturnValue(fakeWin);
    vi.stubGlobal('window', {open: openSpy});

    const printed = printAsymmetricCirclesSvg(DEFAULT_ASYMMETRIC_CIRCLES_SPEC);
    expect(printed).toBe(true);
    expect(openSpy).toHaveBeenCalledTimes(1);
    expect(openSpy).toHaveBeenCalledWith('', '_blank');
    const featuresArg = openSpy.mock.calls[0][2];
    expect(String(featuresArg ?? '')).not.toMatch(/noopener|noreferrer/i);
    expect(docOpen).toHaveBeenCalledTimes(1);
    expect(docWrite).toHaveBeenCalledTimes(1);
    expect(docClose).toHaveBeenCalledTimes(1);
    expect(fakeWin.opener).toBeNull();
    expect(written.join('')).toContain('@page { size: letter portrait; margin: 0; }');
    expect(written.join('')).toContain('window.focus();window.print();');

    // Popup blocked (window.open returns null) -> falls back to SVG download and returns false.
    openSpy.mockReturnValueOnce(null);
    const clickSpy = vi.fn();
    const anchor = {href: '', download: '', click: clickSpy};
    vi.stubGlobal('document', {createElement: vi.fn(() => anchor)});
    const createUrlSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:circles-test');
    const revokeUrlSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});

    const fallbackResult = printAsymmetricCirclesSvg(DEFAULT_ASYMMETRIC_CIRCLES_SPEC);
    expect(fallbackResult).toBe(false);
    expect(createUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(anchor.download).toBe('theia-asymmetric-circles-4x11-18mm-d11mm-letter.svg');
    expect(revokeUrlSpy).toHaveBeenCalledWith('blob:circles-test');

    createUrlSpy.mockRestore();
    revokeUrlSpy.mockRestore();
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});
