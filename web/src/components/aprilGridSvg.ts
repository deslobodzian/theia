// Pure client-side, zero-CDN printable AprilGrid (tag36h11) SVG target generator.
// Bit patterns & bit coordinates match official April Robotics Lab tag36h11.c
// and vision/core/calibration_session.cc CalibrationBoardSpec::MakeAprilGrid().

export interface AprilGridSvgSpec {
  board_type: 'aprilgrid' | 'single_tag';
  cols: number;
  rows: number;
  tag_size_m: number;
  tag_spacing_ratio: number;
  first_tag_id: number;
}

// First 80 canonical tag36h11 36-bit codes (IDs 0..79) from tag36h11.c
const TAG36H11_CODES: readonly bigint[] = [
  0x0000000d7e00984bn, 0x0000000dda664ca7n, 0x0000000dc4a1c821n, 0x0000000e17b470e9n,
  0x0000000ef91d01b1n, 0x0000000f429cdd73n, 0x000000005da29225n, 0x00000001106cba43n,
  0x0000000223bed79dn, 0x000000021f51213cn, 0x000000033eb19ca6n, 0x00000003f76eb0f8n,
  0x0000000469a97414n, 0x000000045dcfe0b0n, 0x00000004a6465f72n, 0x000000051801db96n,
  0x00000005eb946b4en, 0x000000068a7cc2ecn, 0x00000006f0ba2652n, 0x000000078765559dn,
  0x000000087b83d129n, 0x000000086cc4a5c5n, 0x00000008b64df90fn, 0x00000009c577b611n,
  0x0000000a3810f2f5n, 0x0000000af4d75b83n, 0x0000000b59a03fefn, 0x0000000bb1096f85n,
  0x0000000d1b92fc76n, 0x0000000d0dd509d2n, 0x0000000e2cfda160n, 0x00000002ff497c63n,
  0x000000047240671bn, 0x00000005047a2e55n, 0x0000000635ca87c7n, 0x0000000691254166n,
  0x000000068f43d94an, 0x00000006ef24bdb6n, 0x00000008cdd8f886n, 0x00000009de96b718n,
  0x0000000aff6e5a8an, 0x0000000bae46f029n, 0x0000000d225b6d59n, 0x0000000df8ba8c01n,
  0x0000000e3744a22fn, 0x0000000fbb59375dn, 0x000000018a916828n, 0x000000022f29c1ban,
  0x0000000286887d58n, 0x000000041392322en, 0x000000075d18ecd1n, 0x000000087c302743n,
  0x00000008c6317ba9n, 0x00000009e40f36d7n, 0x0000000c0e5a806an, 0x0000000cc78cb87cn,
  0x000000012d2f2d01n, 0x0000000379f36a21n, 0x00000006973f59acn, 0x00000007789ea9f4n,
  0x00000008f1c73e84n, 0x00000008dd287a20n, 0x000000094a4eee4cn, 0x0000000a455379b5n,
  0x0000000a9e92987dn, 0x0000000bd25cb40bn, 0x0000000be98d3582n, 0x0000000d3d5972b2n,
  0x000000014c53d7c7n, 0x00000004f1796936n, 0x00000004e71fed1an, 0x000000066d46fae0n,
  0x0000000a55abb933n, 0x0000000ebee1accan, 0x00000001ad4ba6a4n, 0x0000000305b17571n,
  0x0000000553611351n, 0x000000059ca62775n, 0x00000007819cb6a1n, 0x0000000edb7bc9ebn,
];

// Canonical tag36h11 bit coordinates inside the 8x8 black tag border (1..6)
const BIT_X: readonly number[] = [
  1, 2, 3, 4, 5, 2, 3, 4, 3, 6, 6, 6, 6, 6, 5, 5, 5, 4,
  6, 5, 4, 3, 2, 5, 4, 3, 4, 1, 1, 1, 1, 1, 2, 2, 2, 3,
];
const BIT_Y: readonly number[] = [
  1, 1, 1, 1, 1, 2, 2, 2, 3, 1, 2, 3, 4, 5, 2, 3, 4, 3,
  6, 6, 6, 6, 6, 5, 5, 5, 4, 6, 5, 4, 3, 2, 5, 4, 3, 4,
];

export const MAX_PRINTABLE_TAG_ID = TAG36H11_CODES.length - 1;

function fmt(n: number): string {
  return Number(n.toFixed(3)).toString();
}

function renderTagGroup(tagId: number, xMm: number, yMm: number, sizeMm: number): string {
  if (!Number.isInteger(tagId) || tagId < 0 || tagId >= TAG36H11_CODES.length) {
    throw new Error(
      `Tag ID ${tagId} exceeds printable tag36h11 table (0–${MAX_PRINTABLE_TAG_ID}).`,
    );
  }
  const code = TAG36H11_CODES[tagId];
  const cell = sizeMm / 8;
  // Tiny overlap (+0.04 mm) prevents anti-aliased hairline seams between adjacent white cells when printed
  const whiteW = cell + 0.04;

  const rects: string[] = [
    `<rect x="${fmt(xMm)}" y="${fmt(yMm)}" width="${fmt(sizeMm)}" height="${fmt(sizeMm)}" fill="#000000"/>`,
  ];

  for (let i = 0; i < 36; i++) {
    const bit = (code >> BigInt(35 - i)) & 1n;
    if (bit === 1n) {
      const rx = xMm + BIT_X[i] * cell - 0.02;
      const ry = yMm + BIT_Y[i] * cell - 0.02;
      rects.push(
        `<rect x="${fmt(rx)}" y="${fmt(ry)}" width="${fmt(whiteW)}" height="${fmt(whiteW)}" fill="#FFFFFF"/>`,
      );
    }
  }

  return `<g data-tag-id="${tagId}">${rects.join('')}</g>`;
}

/**
 * Generates an exact physical-millimeter printable SVG for either a multi-tag AprilGrid
 * or a single tag36h11 target matching CalibrationBoardSpec::MakeAprilGrid().
 */
export function generateAprilGridSvg(spec: AprilGridSvgSpec): string {
  if (!Number.isFinite(spec.first_tag_id)) {
    throw new Error('Invalid first_tag_id for AprilGrid SVG.');
  }
  const isSingle = spec.board_type === 'single_tag';
  const cols = isSingle ? 1 : Math.max(2, Math.min(12, Math.round(spec.cols)));
  const rows = isSingle ? 1 : Math.max(2, Math.min(12, Math.round(spec.rows)));
  const tagSizeMm = Math.max(10, Math.min(1000, spec.tag_size_m * 1000));
  const spacingRatio = isSingle ? 0 : Math.max(0.05, Math.min(2.0, spec.tag_spacing_ratio));
  const spacingMm = tagSizeMm * spacingRatio;
  const pitchMm = tagSizeMm + spacingMm;
  const firstId = Math.round(spec.first_tag_id);
  const lastId = firstId + cols * rows - 1;

  if (firstId < 0 || lastId > MAX_PRINTABLE_TAG_ID) {
    throw new Error(
      `Printable AprilGrid SVG only embeds tag36h11 IDs 0–${MAX_PRINTABLE_TAG_ID}; requested board requires IDs ${firstId}–${lastId}.`,
    );
  }

  const gridW = cols * tagSizeMm + Math.max(0, cols - 1) * spacingMm;
  const gridH = rows * tagSizeMm + Math.max(0, rows - 1) * spacingMm;

  // Quiet white margin >= 1.5 tag cells (minimum 12 mm) + bottom footer for ruler & spec
  const quietMm = Math.max(12, tagSizeMm * 0.25);
  const footerMm = 26;
  const totalW = Math.max(gridW + quietMm * 2, 130);
  const totalH = gridH + quietMm * 2 + footerMm;

  const startX = (totalW - gridW) / 2;
  const startY = quietMm;

  const tagGroups: string[] = [];
  let id = firstId;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const tx = startX + c * pitchMm;
      const ty = startY + r * pitchMm;
      tagGroups.push(renderTagGroup(id, tx, ty, tagSizeMm));
      id += 1;
    }
  }

  const barY = startY + gridH + quietMm + 4;
  const barLenMm = totalW - 24 >= 100 ? 100 : 50;
  const barX = 12;

  const ticks: string[] = [];
  for (let mm = 0; mm <= barLenMm; mm += 10) {
    const h = mm % 50 === 0 ? 4.5 : 2.5;
    ticks.push(
      `<line x1="${fmt(barX + mm)}" y1="${fmt(barY)}" x2="${fmt(barX + mm)}" y2="${fmt(barY + h)}" stroke="#11161D" stroke-width="0.4"/>`,
    );
  }

  const title = isSingle
    ? `FRC Vision Single Tag (tag36h11 #${firstId}) — ${tagSizeMm.toFixed(1)} mm (${spec.tag_size_m.toFixed(4)} m)`
    : `FRC Vision AprilGrid ${cols}x${rows} (tag36h11 IDs ${firstId}–${lastId}) — Tag ${tagSizeMm.toFixed(1)} mm (${spec.tag_size_m.toFixed(4)} m), Gap ${spacingMm.toFixed(1)} mm (${spacingRatio.toFixed(2)}x)`;

  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${fmt(totalW)}mm" height="${fmt(totalH)}mm" viewBox="0 0 ${fmt(totalW)} ${fmt(totalH)}">`,
    `<title>${title}</title>`,
    `<rect x="0" y="0" width="${fmt(totalW)}" height="${fmt(totalH)}" fill="#FFFFFF"/>`,
    `<rect x="1" y="1" width="${fmt(totalW - 2)}" height="${fmt(totalH - 2)}" fill="none" stroke="#CBD2DA" stroke-width="0.35"/>`,
    tagGroups.join('\n'),
    `<!-- Scale verification bar & print instructions -->`,
    `<line x1="${fmt(barX)}" y1="${fmt(barY)}" x2="${fmt(barX + barLenMm)}" y2="${fmt(barY)}" stroke="#11161D" stroke-width="0.6"/>`,
    ticks.join(''),
    `<text x="${fmt(barX)}" y="${fmt(barY + 9.5)}" font-family="ui-monospace, Menlo, monospace" font-size="3.4" font-weight="700" fill="#11161D">SCALE CHECK: ${barLenMm} mm (${(barLenMm / 25.4).toFixed(2)} in) — Print at 100% / Actual Size (NO Fit-to-Page)</text>`,
    `<text x="${fmt(barX)}" y="${fmt(barY + 14.5)}" font-family="system-ui, -apple-system, sans-serif" font-size="3.2" fill="#4B5563">${title} · Mount flat on rigid foamcore/aluminum before calibrating</text>`,
    `</svg>`,
  ].join('\n');
}

export function downloadAprilGridSvg(spec: AprilGridSvgSpec): void {
  const svg = generateAprilGridSvg(spec);
  const blob = new Blob([svg], {type: 'image/svg+xml;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const mm = Math.round(spec.tag_size_m * 1000);
  a.href = url;
  a.download =
    spec.board_type === 'single_tag'
      ? `frc-tag36h11-id${spec.first_tag_id}-${mm}mm.svg`
      : `frc-aprilgrid-tag36h11-${spec.cols}x${spec.rows}-${mm}mm.svg`;
  a.click();
  URL.revokeObjectURL(url);
}

export function printAprilGridSvg(spec: AprilGridSvgSpec): boolean {
  const svg = generateAprilGridSvg(spec);
  const win = window.open('', '_blank', 'noopener,noreferrer');
  if (!win) {
    downloadAprilGridSvg(spec);
    return false;
  }
  win.document.open();
  win.document.write(
    `<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Print AprilGrid Target</title>` +
      `<style>@page{margin:6mm}html,body{margin:0;padding:0;background:#fff}svg{display:block;margin:0 auto}</style>` +
      `</head><body>${svg}<script>window.onload=function(){window.print();};</script></body></html>`,
  );
  win.document.close();
  return true;
}
