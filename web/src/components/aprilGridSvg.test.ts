import {describe, expect, it} from 'vitest';
import {generateAprilGridSvg, MAX_PRINTABLE_TAG_ID} from './aprilGridSvg';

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
});
