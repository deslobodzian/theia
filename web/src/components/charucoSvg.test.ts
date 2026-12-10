import {afterEach, describe, expect, it, vi} from 'vitest';
import {
  ARUCO_DICTIONARIES,
  ARUCO_DICTIONARY_IDS,
  type ArucoDictionaryId,
  getArucoDictionary,
  getArucoMarkerBit,
  getArucoMarkerBitMatrix,
  isArucoDictionaryId,
} from './arucoDictionaries';
import {
  MAX_CHARUCO_SQUARE_SIZE_M as WIRE_MAX_CHARUCO_SQUARE_SIZE_M,
} from '../types';
import {
  buildCharucoPrintHtml,
  CHARUCO_PAPER_PRESETS,
  CHARUCO_PAPER_PRINTER_MARGIN_MM,
  CHARUCO_PAPERS,
  CHARUCO_QUIET_GAP_MM,
  type CharucoSvgSpec,
  checkCharucoPaperFit,
  DEFAULT_CHARUCO_SPEC,
  escapeXml,
  generateCharucoSvg,
  isCharucoMarkerSquare,
  MAX_CHARUCO_SQUARE_SIZE_M,
  printCharucoSvg,
} from './charucoSvg';

function assertZeroExternalUrls(content: string): void {
  const withoutSvgXmlns = content.replaceAll('http://www.w3.org/2000/svg', '');
  expect(withoutSvgXmlns).not.toMatch(/https?:\/\//i);
  expect(withoutSvgXmlns).not.toMatch(/@import/i);
  expect(withoutSvgXmlns).not.toMatch(/<link\b/i);
}

function countWhiteBits(dict: ArucoDictionaryId, markerId: number): number {
  const matrix = getArucoMarkerBitMatrix(dict, markerId);
  let count = 0;
  for (const row of matrix) {
    for (const bit of row) {
      if (bit) {
        count += 1;
      }
    }
  }
  return count;
}

describe('arucoDictionaries (canonical OpenCV 4.11)', () => {
  it('embeds exact marker counts, grid sizes, and unique codes for all 4 dictionaries', () => {
    expect(ARUCO_DICTIONARY_IDS).toEqual(['4x4_50', '5x5_100', '6x6_250', 'apriltag_36h11']);

    expect(ARUCO_DICTIONARIES['4x4_50'].markerBits).toBe(4);
    expect(ARUCO_DICTIONARIES['4x4_50'].markerCount).toBe(50);
    expect(ARUCO_DICTIONARIES['5x5_100'].markerBits).toBe(5);
    expect(ARUCO_DICTIONARIES['5x5_100'].markerCount).toBe(100);
    expect(ARUCO_DICTIONARIES['6x6_250'].markerBits).toBe(6);
    expect(ARUCO_DICTIONARIES['6x6_250'].markerCount).toBe(250);
    expect(ARUCO_DICTIONARIES['apriltag_36h11'].markerBits).toBe(6);
    expect(ARUCO_DICTIONARIES['apriltag_36h11'].markerCount).toBeGreaterThanOrEqual(80);
    expect(ARUCO_DICTIONARIES['apriltag_36h11'].markerCount).toBe(100);

    for (const id of ARUCO_DICTIONARY_IDS) {
      expect(isArucoDictionaryId(id)).toBe(true);
      const dict = getArucoDictionary(id);
      expect(dict.codes.length).toBe(dict.markerCount);
      const uniqueCodes = new Set(dict.codes);
      expect(uniqueCodes.size).toBe(dict.markerCount);
    }
    expect(isArucoDictionaryId('unknown_dict')).toBe(false);
  });

  it('matches canonical OpenCV 4.11 marker 0 row-major bit matrices across all 4 dictionaries', () => {
    // Verified directly against cv2.aruco.generateImageMarker(dict, 0, bits + 2)[1:-1, 1:-1] > 127.
    const toGrid = (rows: string[]): boolean[][] =>
      rows.map((r) => [...r].map((ch) => ch === '1'));

    expect(getArucoMarkerBitMatrix('4x4_50', 0)).toEqual(
      toGrid(['1011', '0101', '0011', '0010']),
    );
    expect(getArucoMarkerBitMatrix('5x5_100', 0)).toEqual(
      toGrid(['10100', '01011', '01100', '10101', '11100']),
    );
    expect(getArucoMarkerBitMatrix('6x6_250', 0)).toEqual(
      toGrid(['000111', '100011', '110111', '011000', '001010', '100110']),
    );
    expect(getArucoMarkerBitMatrix('apriltag_36h11', 0)).toEqual(
      toGrid(['001000', '011010', '000101', '000110', '101110', '101011']),
    );

    // Consistency between getArucoMarkerBit and getArucoMarkerBitMatrix.
    for (const id of ARUCO_DICTIONARY_IDS) {
      const dict = getArucoDictionary(id);
      for (const markerId of [0, dict.markerCount - 1]) {
        const mat = getArucoMarkerBitMatrix(id, markerId);
        for (let r = 0; r < dict.markerBits; r++) {
          for (let c = 0; c < dict.markerBits; c++) {
            expect(getArucoMarkerBit(id, markerId, r, c)).toBe(mat[r][c]);
          }
        }
      }
    }
  });

  it('fails closed on invalid dictionary IDs, marker IDs, and bit coordinates', () => {
    expect(() => getArucoDictionary('bad' as ArucoDictionaryId)).toThrow(/Unsupported ArUco/);
    expect(() => getArucoMarkerBitMatrix('4x4_50', -1)).toThrow(/out of range/);
    expect(() => getArucoMarkerBitMatrix('4x4_50', 50)).toThrow(/out of range/);
    expect(() => getArucoMarkerBitMatrix('4x4_50', 1.5)).toThrow(/out of range/);
    expect(() => getArucoMarkerBit('5x5_100', 0, -1, 0)).toThrow(/out of range/);
    expect(() => getArucoMarkerBit('5x5_100', 0, 0, 5)).toThrow(/out of range/);
  });
});

describe('charucoSvg', () => {
  it('fits the default 9x6 25mm ChArUco board comfortably on BOTH US Letter and A4 landscape', () => {
    const letterFit = checkCharucoPaperFit(DEFAULT_CHARUCO_SPEC, 'letter');
    expect(letterFit.paperSize).toBe('letter');
    expect(letterFit.orientation).toBe('landscape');
    expect(letterFit.squaresX).toBe(9);
    expect(letterFit.squaresY).toBe(6);
    expect(letterFit.innerCols).toBe(8);
    expect(letterFit.innerRows).toBe(5);
    expect(letterFit.innerCorners).toBe(40);
    expect(letterFit.blackSquares).toBe(27);
    expect(letterFit.markerCount).toBe(27);
    expect(letterFit.squareSizeMm).toBeCloseTo(25.0, 6);
    expect(letterFit.markerSizeMm).toBeCloseTo(18.75, 6);
    expect(letterFit.boardWidthMm).toBeCloseTo(225.0, 6);
    expect(letterFit.boardHeightMm).toBeCloseTo(150.0, 6);
    expect(letterFit.pageWidthMm).toBeCloseTo(CHARUCO_PAPERS.letter.longMm, 6);
    expect(letterFit.pageHeightMm).toBeCloseTo(CHARUCO_PAPERS.letter.shortMm, 6);
    expect(letterFit.fitsSelectedPaper).toBe(true);
    expect(letterFit.fitsLetter).toBe(true);
    expect(letterFit.fitsA4).toBe(true);
    expect(letterFit.fitsBothLetterAndA4).toBe(true);

    const a4Fit = checkCharucoPaperFit(DEFAULT_CHARUCO_SPEC, 'a4');
    expect(a4Fit.orientation).toBe('landscape');
    expect(a4Fit.pageWidthMm).toBeCloseTo(CHARUCO_PAPERS.a4.longMm, 6);
    expect(a4Fit.pageHeightMm).toBeCloseTo(CHARUCO_PAPERS.a4.shortMm, 6);
    expect(a4Fit.fitsSelectedPaper).toBe(true);
    expect(a4Fit.fitsBothLetterAndA4).toBe(true);

    // Every built-in normal-paper preset must fit BOTH US Letter and A4.
    for (const preset of CHARUCO_PAPER_PRESETS) {
      const fit = checkCharucoPaperFit({...preset, paper_size: 'letter'});
      expect(fit.fitsBothLetterAndA4).toBe(true);
    }
  });

  it('auto-selects portrait for tall or square boards and detects oversized boards cleanly', () => {
    const tallFit = checkCharucoPaperFit({
      ...DEFAULT_CHARUCO_SPEC,
      squares_x: 6,
      squares_y: 9,
    });
    expect(tallFit.orientation).toBe('portrait');
    expect(tallFit.fitsBothLetterAndA4).toBe(true);

    const squareFit = checkCharucoPaperFit({
      ...DEFAULT_CHARUCO_SPEC,
      squares_x: 6,
      squares_y: 6,
    });
    expect(squareFit.orientation).toBe('portrait');
    expect(squareFit.fitsBothLetterAndA4).toBe(true);

    // Oversized 12x8 @ 30 mm -> 360x240 mm exceeds both US Letter and A4.
    const oversizedSpec: CharucoSvgSpec = {
      squares_x: 12,
      squares_y: 8,
      square_size_m: 0.03,
      marker_size_m: 0.0225,
      dictionary: '5x5_100',
      paper_size: 'letter',
    };
    const oversized = checkCharucoPaperFit(oversizedSpec);
    expect(oversized.fitsSelectedPaper).toBe(false);
    expect(oversized.fitsLetter).toBe(false);
    expect(oversized.fitsA4).toBe(false);
    expect(oversized.fitsBothLetterAndA4).toBe(false);

    // Applying recommendedMaxSquareSizeBothMm must fit BOTH US Letter and A4.
    const recSqM = oversized.recommendedMaxSquareSizeBothMm / 1000;
    const resized = checkCharucoPaperFit({
      ...oversizedSpec,
      square_size_m: recSqM,
      marker_size_m: recSqM * 0.75,
    });
    expect(resized.fitsBothLetterAndA4).toBe(true);
  });

  it('generates exact millimeter SVG geometry, square counts, marker counts, and 100mm ruler', () => {
    const svg = generateCharucoSvg(DEFAULT_CHARUCO_SPEC);
    expect(svg).toContain('width="279.4mm" height="215.9mm" viewBox="0 0 279.4 215.9"');
    expect(svg).toContain('data-charuco-board="9x6"');
    expect(svg).toContain('data-inner-corners="8x5"');
    expect(svg).toContain('data-square-mm="25"');
    expect(svg).toContain('data-marker-mm="18.75"');
    expect(svg).toContain('data-dictionary="5x5_100"');
    expect(svg).toContain('data-legacy-pattern="false"');
    expect(svg).toContain('data-charuco-squares="27"');
    expect(svg).toContain('data-charuco-markers="27"');
    expect(svg).toContain('data-scale-bar-mm="100"');
    expect(svg).toContain('100 mm (3.94 in) SCALE CHECK');
    expect(svg).toContain('Print at 100% / Actual Size');

    // Verify exact 27 black chessboard square rects inside data-charuco-squares.
    const squaresBlock = svg.match(/<g data-charuco-squares="27">([\s\S]*?)<\/g>/);
    expect(squaresBlock).not.toBeNull();
    const blackRects = [...(squaresBlock?.[1].matchAll(/<rect x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)" fill="#000000"\/>/g) ?? [])];
    expect(blackRects).toHaveLength(27);
    for (const m of blackRects) {
      expect(Number(m[3])).toBeCloseTo(25, 3);
      expect(Number(m[4])).toBeCloseTo(25, 3);
    }

    // Verify centered margins exceed printer margin on every side.
    const minX = Math.min(...blackRects.map((m) => Number(m[1])));
    const minY = Math.min(...blackRects.map((m) => Number(m[2])));
    expect(minX).toBeGreaterThanOrEqual(CHARUCO_PAPER_PRINTER_MARGIN_MM);
    expect(minY).toBeGreaterThanOrEqual(CHARUCO_PAPER_PRINTER_MARGIN_MM);

    // Verify exact 27 marker groups (IDs 0..26) with exact 18.75 mm black outer rects
    // and exact white data cell counts matching the 5x5_100 bit matrices.
    const markerMatches = [...svg.matchAll(/<g data-marker-id="(\d+)" data-square-col="(\d+)" data-square-row="(\d+)">([\s\S]*?)<\/g>/g)];
    expect(markerMatches).toHaveLength(27);
    expect(Number(markerMatches[0][1])).toBe(0);
    expect(Number(markerMatches[0][2])).toBe(1); // legacy=false -> (0,0) black, marker 0 at (1,0)
    expect(Number(markerMatches[0][3])).toBe(0);
    expect(Number(markerMatches[26][1])).toBe(26);
    expect(Number(markerMatches[26][2])).toBe(8);
    expect(Number(markerMatches[26][3])).toBe(5);

    for (const mm of markerMatches) {
      const markerId = Number(mm[1]);
      const col = Number(mm[2]);
      const row = Number(mm[3]);
      const body = mm[4];
      const blackOuter = body.match(/<rect x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)" fill="#000000"\/>/);
      expect(blackOuter).not.toBeNull();
      expect(Number(blackOuter?.[3])).toBeCloseTo(18.75, 3);
      expect(Number(blackOuter?.[4])).toBeCloseTo(18.75, 3);
      // Verify marker is centered inside its 25 mm square (offset = (25 - 18.75) / 2 = 3.125 mm).
      const expectedMx = minX + col * 25 + 3.125;
      const expectedMy = minY + row * 25 + 3.125;
      expect(Number(blackOuter?.[1])).toBeCloseTo(expectedMx, 2);
      expect(Number(blackOuter?.[2])).toBeCloseTo(expectedMy, 2);

      const whiteCells = [...body.matchAll(/fill="#FFFFFF"\/>/g)];
      expect(whiteCells).toHaveLength(countWhiteBits('5x5_100', markerId));
    }

    // Verify scale bar sits at least CHARUCO_QUIET_GAP_MM below board bottom.
    const boardBottomY = minY + 150;
    const barLine = svg.match(/<g data-scale-bar-mm="100">\n<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"/);
    expect(barLine).not.toBeNull();
    expect(Number(barLine?.[3]) - Number(barLine?.[1])).toBeCloseTo(100, 3);
    expect(Number(barLine?.[2]) - boardBottomY).toBeGreaterThanOrEqual(CHARUCO_QUIET_GAP_MM);

    assertZeroExternalUrls(svg);
  });

  it('matches OpenCV legacy_pattern parity for both even and odd squares_y', () => {
    // Even squares_y (9x6): legacy_pattern=true flips parity so (0,0) has marker 0 and bottom-left (0,5) is black.
    expect(isCharucoMarkerSquare(0, 0, 6, false)).toBe(false);
    expect(isCharucoMarkerSquare(1, 0, 6, false)).toBe(true);
    expect(isCharucoMarkerSquare(0, 0, 6, true)).toBe(true);
    expect(isCharucoMarkerSquare(1, 0, 6, true)).toBe(false);
    expect(isCharucoMarkerSquare(0, 5, 6, true)).toBe(false);

    const legacyEvenSvg = generateCharucoSvg({
      ...DEFAULT_CHARUCO_SPEC,
      legacy_pattern: true,
    });
    expect(legacyEvenSvg).toContain('data-legacy-pattern="true"');
    expect(legacyEvenSvg).toContain('Legacy (&lt;4.7)');
    const legacyMarkers = [...legacyEvenSvg.matchAll(/<g data-marker-id="(\d+)" data-square-col="(\d+)" data-square-row="(\d+)">/g)];
    expect(legacyMarkers).toHaveLength(27);
    expect([Number(legacyMarkers[0][1]), Number(legacyMarkers[0][2]), Number(legacyMarkers[0][3])]).toEqual([0, 0, 0]);
    expect([Number(legacyMarkers[26][1]), Number(legacyMarkers[26][2]), Number(legacyMarkers[26][3])]).toEqual([26, 7, 5]);

    // Odd squares_y (7x5): legacy_pattern=true has identical parity to legacy_pattern=false ((0,0) is black).
    expect(isCharucoMarkerSquare(0, 0, 5, false)).toBe(false);
    expect(isCharucoMarkerSquare(0, 0, 5, true)).toBe(false);
    expect(isCharucoMarkerSquare(1, 0, 5, true)).toBe(true);
    expect(isCharucoMarkerSquare(0, 4, 5, true)).toBe(false);

    const legacyOddSvg = generateCharucoSvg({
      squares_x: 7,
      squares_y: 5,
      square_size_m: 0.03,
      marker_size_m: 0.0225,
      dictionary: '4x4_50',
      legacy_pattern: true,
    });
    expect(legacyOddSvg).toContain('data-charuco-squares="18"');
    expect(legacyOddSvg).toContain('data-charuco-markers="17"');
    expect(legacyOddSvg).toContain('<g data-marker-id="0" data-square-col="1" data-square-row="0">');
  });

  it('renders all 4 ArUco dictionaries cleanly with exact white-cell counts', () => {
    for (const dictionary of ARUCO_DICTIONARY_IDS) {
      const svg = generateCharucoSvg({
        ...DEFAULT_CHARUCO_SPEC,
        dictionary,
      });
      expect(svg).toContain(`data-dictionary="${dictionary}"`);
      const m0 = svg.match(/<g data-marker-id="0"[^>]*>([\s\S]*?)<\/g>/);
      expect(m0).not.toBeNull();
      const whiteCount = [...(m0?.[1].matchAll(/fill="#FFFFFF"\/>/g) ?? [])].length;
      expect(whiteCount).toBe(countWhiteBits(dictionary, 0));
      assertZeroExternalUrls(svg);
    }
  });

  it('builds offline print HTML with auto landscape/portrait @page rules and XML escaping', () => {
    const letterLandscapeHtml = buildCharucoPrintHtml({
      ...DEFAULT_CHARUCO_SPEC,
      paper_size: 'letter',
    });
    expect(letterLandscapeHtml).toContain('@page { size: letter landscape; margin: 0; }');
    expect(letterLandscapeHtml).toContain('width:279.4mm;height:215.9mm;overflow:hidden;');
    assertZeroExternalUrls(letterLandscapeHtml);

    const a4LandscapeHtml = buildCharucoPrintHtml({
      ...DEFAULT_CHARUCO_SPEC,
      paper_size: 'a4',
    });
    expect(a4LandscapeHtml).toContain('@page { size: a4 landscape; margin: 0; }');
    expect(a4LandscapeHtml).toContain('width:297mm;height:210mm;overflow:hidden;');
    assertZeroExternalUrls(a4LandscapeHtml);

    const a4PortraitHtml = buildCharucoPrintHtml({
      ...DEFAULT_CHARUCO_SPEC,
      squares_x: 6,
      squares_y: 9,
      paper_size: 'a4',
    });
    expect(a4PortraitHtml).toContain('@page { size: a4 portrait; margin: 0; }');
    assertZeroExternalUrls(a4PortraitHtml);

    const oversizedHtml = buildCharucoPrintHtml({
      squares_x: 12,
      squares_y: 8,
      square_size_m: 0.03,
      marker_size_m: 0.0225,
      dictionary: '5x5_100',
      paper_size: 'letter',
    });
    expect(oversizedHtml).toContain('@page { size: 376mm 278mm; margin: 0; }');
    assertZeroExternalUrls(oversizedHtml);

    expect(escapeXml(`A & B < "C" > 'D'`)).toBe('A &amp; B &lt; &quot;C&quot; &gt; &#39;D&#39;');
  });

  it('fails closed on out-of-range dimensions, marker ratios, dictionary overflow, and bad inputs', () => {
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, squares_x: 2}),
    ).toThrow(/squares_x/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, squares_y: 21}),
    ).toThrow(/squares_y/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, squares_x: 5.5}),
    ).toThrow(/squares_x/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, square_size_m: 0.004}),
    ).toThrow(/square_size_m/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, square_size_m: 1.01, marker_size_m: 0.75}),
    ).toThrow(/square_size_m/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, square_size_m: Number.NaN}),
    ).toThrow(/square_size_m/);

    // Large-format squares up to the 1.0 m wire ceiling (shared with web/src/types.ts)
    // must succeed without throwing and report fitsSelectedPaper=false.
    expect(MAX_CHARUCO_SQUARE_SIZE_M).toBe(WIRE_MAX_CHARUCO_SQUARE_SIZE_M);
    const largeSquareSpec: CharucoSvgSpec = {
      ...DEFAULT_CHARUCO_SPEC,
      squares_x: 5,
      squares_y: 4,
      square_size_m: 0.75,
      marker_size_m: 0.5625,
    };
    const largeFit = checkCharucoPaperFit(largeSquareSpec, 'letter');
    expect(largeFit.fitsSelectedPaper).toBe(false);
    expect(largeFit.boardWidthMm).toBeCloseTo(3750, 6);
    expect(generateCharucoSvg(largeSquareSpec)).toContain('data-square-mm="750"');
    expect(
      generateCharucoSvg({
        ...largeSquareSpec,
        square_size_m: 1.0,
        marker_size_m: 0.75,
      }),
    ).toContain('data-square-mm="1000"');
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, marker_size_m: 0}),
    ).toThrow(/marker_size_m/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, marker_size_m: 0.025}),
    ).toThrow(/marker_size_m/);
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, marker_size_m: 0.024}),
    ).toThrow(/marker_size_m/); // 0.96 > 0.95
    expect(() =>
      generateCharucoSvg({...DEFAULT_CHARUCO_SPEC, marker_size_m: 0.004}),
    ).toThrow(/marker_size_m/); // 0.16 < 0.20

    // 11x10 requires 55 markers -> exceeds 4x4_50 capacity (50).
    expect(() =>
      generateCharucoSvg({
        squares_x: 11,
        squares_y: 10,
        square_size_m: 0.02,
        marker_size_m: 0.015,
        dictionary: '4x4_50',
      }),
    ).toThrow(/exceeding DICT_4X4_50 capacity/);

    // 15x14 requires 105 markers -> exceeds 5x5_100 and apriltag_36h11 capacity (100).
    expect(() =>
      generateCharucoSvg({
        squares_x: 15,
        squares_y: 14,
        square_size_m: 0.015,
        marker_size_m: 0.011,
        dictionary: 'apriltag_36h11',
      }),
    ).toThrow(/exceeding DICT_APRILTAG_36h11 capacity/);

    expect(() =>
      generateCharucoSvg({
        ...DEFAULT_CHARUCO_SPEC,
        dictionary: '7x7_1000' as ArucoDictionaryId,
      }),
    ).toThrow(/Unsupported ChArUco ArUco dictionary/);

    expect(() =>
      generateCharucoSvg({
        ...DEFAULT_CHARUCO_SPEC,
        paper_size: 'legal' as 'letter',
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

    const printed = printCharucoSvg(DEFAULT_CHARUCO_SPEC);
    expect(printed).toBe(true);
    expect(openSpy).toHaveBeenCalledTimes(1);
    expect(openSpy).toHaveBeenCalledWith('', '_blank');
    const featuresArg = openSpy.mock.calls[0][2];
    expect(String(featuresArg ?? '')).not.toMatch(/noopener|noreferrer/i);
    expect(docOpen).toHaveBeenCalledTimes(1);
    expect(docWrite).toHaveBeenCalledTimes(1);
    expect(docClose).toHaveBeenCalledTimes(1);
    expect(fakeWin.opener).toBeNull();
    expect(written.join('')).toContain('@page { size: letter landscape; margin: 0; }');
    expect(written.join('')).toContain('window.focus();window.print();');

    // Popup blocked (window.open returns null) -> falls back to SVG download and returns false.
    openSpy.mockReturnValueOnce(null);
    const clickSpy = vi.fn();
    const anchor = {href: '', download: '', click: clickSpy};
    vi.stubGlobal('document', {createElement: vi.fn(() => anchor)});
    const createUrlSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:charuco-test');
    const revokeUrlSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});

    const fallbackResult = printCharucoSvg(DEFAULT_CHARUCO_SPEC);
    expect(fallbackResult).toBe(false);
    expect(createUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(anchor.download).toBe('theia-charuco-9x6-25mm-5x5_100-letter.svg');
    expect(revokeUrlSpy).toHaveBeenCalledWith('blob:charuco-test');

    createUrlSpy.mockRestore();
    revokeUrlSpy.mockRestore();
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});
