// Canonical OpenCV 4.11 ArUco dictionary bit tables for pure client-side,
// zero-dependency, zero-CDN printable ChArUco target generation.
//
// Bit encoding: row-major MSB-first bigint where bit index (row * markerBits + col)
// corresponds to ((code >> BigInt(totalBits - 1 - bitIndex)) & 1n):
//   1n = white cell, 0n = black cell, row 0 = top, col 0 = left.
// Every rendered marker adds a 1-cell solid black outer border around the inner
// (markerBits x markerBits) data grid, matching cv2.aruco.generateImageMarker(..., borderBits=1).
//
// Note on 'apriltag_36h11': OpenCV DICT_APRILTAG_36h11 is rotated 180 degrees relative
// to April Robotics Lab tag36h11.c / aprilGridSvg.ts. Using OpenCV's canonical orientation
// guarantees printed ChArUco boards scan natively upright in Theia, OpenCV, PhotonVision,
// and Limelight with identical corner IDs.

export type ArucoDictionaryId = '4x4_50' | '5x5_100' | '6x6_250' | 'apriltag_36h11';

export interface ArucoDictionarySpec {
  readonly id: ArucoDictionaryId;
  readonly label: string;
  readonly opencvName: string;
  /** Inner data grid size in cells (full marker with outer black border is markerBits + 2). */
  readonly markerBits: number;
  readonly markerCount: number;
  readonly codes: readonly bigint[];
}

export const ARUCO_MARKER_BORDER_BITS = 1;
const DICT_4X4_DATA_BITS_SIDE = 4;
const DICT_5X5_DATA_BITS_SIDE = 5;
const DICT_6X6_DATA_BITS_SIDE = 6;

// Canonical OpenCV 4.11 DICT_4X4_50 (50 markers, 4x4 = 16 data bits).
const DICT_4X4_50_CODES: readonly bigint[] = [
  0xb532n, 0x0f9an, 0x332dn, 0x9946n, 0x549en, 0x79cdn, 0x9e2en, 0xc4f2n,
  0xfedan, 0xcf56n, 0xf991n, 0x11a7n, 0x0eb7n, 0x2a0fn, 0x24b1n, 0x263en,
  0x4665n, 0x6600n, 0x6c5en, 0x76afn, 0x868bn, 0xb02bn, 0xccd5n, 0xdd82n,
  0xfe47n, 0x9471n, 0xace4n, 0xa554n, 0x2123n, 0x346fn, 0x4415n, 0x57b2n,
  0x9ecfn, 0xf0cbn, 0x08aen, 0x0929n, 0x1875n, 0x04ffn, 0x0df6n, 0x1c5an,
  0x1718n, 0x2a28n, 0x328cn, 0x38b2n, 0x24e8n, 0x2eebn, 0x2d3fn, 0x4b64n,
  0x502en, 0x5013n,
];

// Canonical OpenCV 4.11 DICT_5X5_100 (100 markers, 5x5 = 25 data bits).
const DICT_5X5_100_CODES: readonly bigint[] = [
  0x145b2bcn, 0x01c06e6n, 0x1af0eddn, 0x10395f7n, 0x1aeb524n, 0x1d4082dn,
  0x0d3d7ecn, 0x0e2146bn, 0x10d6132n, 0x1313fa5n, 0x13cee03n, 0x1a2dac0n,
  0x1e62b11n, 0x05e7166n, 0x1fcfca8n, 0x051e37fn, 0x097a758n, 0x0bea26fn,
  0x0f64dc4n, 0x1061de8n, 0x12dda75n, 0x150e440n, 0x16b0ca1n, 0x0ba12den,
  0x19cd023n, 0x1a59972n, 0x1c3ce8bn, 0x0224246n, 0x03b9672n, 0x024223bn,
  0x027376en, 0x0368873n, 0x040d0cen, 0x04aaac8n, 0x04643ban, 0x07a6fean,
  0x0998aacn, 0x082d101n, 0x09aad1dn, 0x0863c72n, 0x0ad2825n, 0x0a52f9en,
  0x0d849f7n, 0x0c309d9n, 0x0da7e31n, 0x0e9627an, 0x0e9b997n, 0x0f94806n,
  0x0f59125n, 0x0f6b7d7n, 0x11b58e4n, 0x11ad279n, 0x11e380bn, 0x1169445n,
  0x12ffb4an, 0x158cb8dn, 0x15987f0n, 0x1422fdfn, 0x14e1227n, 0x156df22n,
  0x173dbf1n, 0x164c93cn, 0x17cbb86n, 0x1880a87n, 0x19147ddn, 0x184eb8an,
  0x18d85adn, 0x1b2cda9n, 0x1babd73n, 0x1e9d432n, 0x1e76528n, 0x0f5740an,
  0x1b11a53n, 0x018ce65n, 0x02ab219n, 0x098e981n, 0x0a8061cn, 0x141a158n,
  0x185314cn, 0x196d12cn, 0x1fad3a2n, 0x00922b5n, 0x019bce0n, 0x00b547cn,
  0x002c76fn, 0x0132289n, 0x012d2a7n, 0x00c4b43n, 0x0067bc5n, 0x00faa0dn,
  0x01f1f54n, 0x038e879n, 0x0323b23n, 0x02c3647n, 0x02da51bn, 0x02e9d8dn,
  0x027c562n, 0x03efdf5n, 0x0521ee0n, 0x0448efdn,
];

// Canonical OpenCV 4.11 DICT_6X6_250 (250 markers, 6x6 = 36 data bits).
const DICT_6X6_250_CODES: readonly bigint[] = [
  0x1e3dd82a6n, 0x0efba3891n, 0x15907eacdn, 0xc91b3069en, 0xd607d6e15n, 0xd8e8e0e68n,
  0x4268b41f5n, 0x88a50f29an, 0x307d524fdn, 0x3c2f34b3cn, 0x45dfc74e3n, 0x48d85b257n,
  0x710558fc6n, 0x86dcfad07n, 0x8d72a93f6n, 0xa2b89dcden, 0x09fd1e9c4n, 0x154dbd18fn,
  0x300a310e2n, 0x4807efafdn, 0x56df11db6n, 0x66883274cn, 0x76e8cb781n, 0x9a53d9cf3n,
  0xa9cb84024n, 0xc67549490n, 0xc1d288941n, 0xe7480852bn, 0xea2fca848n, 0xe963b77b1n,
  0xfa36652afn, 0x065bff7bdn, 0x0541d72d6n, 0x0cf7246a2n, 0x1338a39ebn, 0x15a893e74n,
  0x3a417ee9en, 0x4f11e26c0n, 0x530db6d20n, 0x589bfae34n, 0x6409e8a0bn, 0x60537a891n,
  0x6159069ban, 0x6bff78d7bn, 0x70ad96a4fn, 0x75846f71an, 0x7a95192fcn, 0x8609760aan,
  0x8a2d44c3fn, 0x93eb78b14n, 0x988da84d4n, 0x9ede2b3c8n, 0xa529e07b8n, 0xb593b855fn,
  0xb7f8e426fn, 0xbc205225en, 0xc04487765n, 0xc4c324259n, 0xc5a91bd8dn, 0xce73e6b2cn,
  0xcd0ca6272n, 0xc9435d44dn, 0xcfbe80f34n, 0xe57d15877n, 0xefc6858e9n, 0xf77ef3772n,
  0x2ce43f254n, 0x2bdcff4b3n, 0x37c7ddbdan, 0xa1a254e0fn, 0xa982c1bb5n, 0xd81b49b08n,
  0x035829f86n, 0x07c4095fcn, 0x0fe26617bn, 0x144836441n, 0x10ad5ffb7n, 0x12829553fn,
  0x16e13184cn, 0x187a496b0n, 0x1ae886112n, 0x1913ae0a1n, 0x1b67b5a17n, 0x25dc95f0bn,
  0x288961f76n, 0x3354146aan, 0x31c16c1f7n, 0x33cb18c66n, 0x3ecfe490fn, 0x464518a3fn,
  0x44ba70b67n, 0x419c623e8n, 0x48d1914a1n, 0x54f499f6dn, 0x575a9c813n, 0x558355b2cn,
  0x57b77610fn, 0x5c3436fe4n, 0x5c48fc77en, 0x5e6eef402n, 0x5f233b6ffn, 0x5b742a632n,
  0x650fa33aen, 0x65d3175ccn, 0x6a9c245aen, 0x69c5f3042n, 0x69d2484ean, 0x7479e2de6n,
  0x72cf23eabn, 0x77b1dc414n, 0x7e0c07217n, 0x7a6970647n, 0x78b2d8707n, 0x79c585794n,
  0x866f59fc6n, 0x82f6727f5n, 0x854e2f414n, 0x9a1185934n, 0x9c7160c97n, 0x9dd194fd8n,
  0xa21e12e38n, 0xae701c82cn, 0xad01219c1n, 0xb0351f9een, 0xb64ad80d4n, 0xb537314b4n,
  0xbeaac7e3bn, 0xbb683dbcfn, 0xc672f72c1n, 0xc1e74dbabn, 0xcb55ee59dn, 0xcba053724n,
  0xd0090fcf1n, 0xd06c3ad54n, 0xd3f120574n, 0xe6e33b1a7n, 0xe3533ea4an, 0xe8068eb14n,
  0xec07c0597n, 0xeaf3803dan, 0xf63b27d88n, 0xf30798379n, 0xfe4bba9b9n, 0xaba57d86bn,
  0xc0d1625abn, 0x13ce7bae7n, 0x4e81fd617n, 0x56e076320n, 0x6a708a540n, 0x72a898a18n,
  0x815d42f80n, 0xcf4cc3d5fn, 0xd6bb65864n, 0xecd313a31n, 0xf521f5207n, 0xf91fa5df7n,
  0x0024f47a7n, 0x00084d882n, 0x043cc2f29n, 0x047b50211n, 0x067ae4c1dn, 0x00aa968a3n,
  0x04d138e94n, 0x0510a80dan, 0x0140b0007n, 0x019d9cee1n, 0x081057e3bn, 0x086b97b66n,
  0x0ee8b860an, 0x0b6c76b9bn, 0x0fdcb98cbn, 0x0fcacf3a0n, 0x14249fd98n, 0x1407201fdn,
  0x150910d57n, 0x135cd7307n, 0x11479abb6n, 0x1cb9a9238n, 0x1cdd07766n, 0x1f2e7c24bn,
  0x196642477n, 0x1957d4c84n, 0x1fa8f4f04n, 0x1b8246ed8n, 0x1baee10fen, 0x22a4b63can,
  0x22bf9012fn, 0x232c15b40n, 0x255aa966cn, 0x27a5afa97n, 0x25f40e425n, 0x286655cden,
  0x2c427e0e0n, 0x2ab97cbd0n, 0x2946e1d23n, 0x2da628410n, 0x2bfb209a6n, 0x368cd66bcn,
  0x3487777c7n, 0x34ddeb840n, 0x3791f76f1n, 0x3a228e175n, 0x3e13bd408n, 0x3c9843ca2n,
  0x39589d179n, 0x3974daeebn, 0x3f6dbc731n, 0x3d6bc050cn, 0x39ab27497n, 0x46024e25en,
  0x4682ba0bcn, 0x42e9cd5aen, 0x44c9b7b3fn, 0x40c7d41e9n, 0x46d2b4ccen, 0x43195356bn,
  0x4122e6dd9n, 0x4753a59abn, 0x4e1ef1e08n, 0x4e4ac0960n, 0x4e5faa06fn, 0x4a8d32943n,
  0x491594b39n, 0x4d4ddb621n, 0x4ba761e81n, 0x49d483d8en, 0x56290ef6cn, 0x537ed5ffcn,
  0x55f5a7afan, 0x55d5ea64fn, 0x581bab1dan, 0x5ebe926ddn, 0x5f10f99b5n, 0x5d1edfa5cn,
  0x5f718df02n, 0x5de11e468n, 0x6033bb247n, 0x64581afe1n, 0x63c8dda76n, 0x61da3d8fdn,
  0x6e3a22afan, 0x6e6105b71n, 0x6a89a9e8cn, 0x6a97224f5n, 0x6b12c3801n, 0x6b684b22an,
  0x6f94c1579n, 0x6da6fea0dn, 0x6feaca457n, 0x703d38a60n,
];

// Canonical OpenCV 4.11 DICT_APRILTAG_36h11 (first 100 markers, IDs 0..99, 6x6 = 36 data bits).
const DICT_APRILTAG_36H11_CODES: readonly bigint[] = [
  0x21a146babn, 0x92d18fe9bn, 0x7089014bbn, 0x193979e27n, 0x44153d3d7n, 0x35cd5b8cfn,
  0xa10ba56a0n, 0x2b874a608n, 0xb57fb8d44n, 0x4e20b5a64n, 0x61d897f2cn, 0xab3469ffcn,
  0x594ca45c2n, 0xfa1c2d2e2n, 0x97c24b972n, 0x75928624an, 0x1caafe99an, 0x3236ddc16n,
  0x884e527d6n, 0x5771a8c7en, 0xf52925b81n, 0x2e59cc1a1n, 0x7fa58ab31n, 0xeb43384f9n,
  0x3913d5345n, 0xd79b1a3b5n, 0x0dfbe768dn, 0x5cd7a031dn, 0xb9c8f7a4bn, 0x46987e06bn,
  0x6e0c5d527n, 0x5bc567bb4n, 0x1e6302bc2n, 0x8ac7d046an, 0xa65fe2326n, 0x5400eb616n,
  0xf7a066836n, 0x2dd0afdf6n, 0x3b9cb60b1n, 0xad6a1caf9n, 0x93b62efb5n, 0xbb210d93dn,
  0xdee55094bn, 0xa0cd1479bn, 0x2a23abb27n, 0x4f67f4b5fn, 0x58a815818n, 0x743427d64n,
  0x1dec40874n, 0x892ab3a02n, 0x38d5742een, 0x0c43567a1n, 0x5db311cb1n, 0xc957ca1f9n,
  0xa22457823n, 0x29ace98f3n, 0xccc52c528n, 0xda8b3578cn, 0xd5b4b9e36n, 0xac9cdd3cen,
  0xcbdaa8391n, 0x1986256b1n, 0xbae6cc889n, 0xdf91b10e5n, 0xa1a9d5a75n, 0x2b651aa9dn,
  0x4d5c2e19dn, 0x5b163736bn, 0xf753d60a8n, 0x5e84b37d2n, 0xfce43a9f2n, 0xbb926d1a6n,
  0xed8d236e5n, 0x6af846f37n, 0xea56a5138n, 0x5d497146cn, 0x470360ecan, 0x8c4bcd67an,
  0x295f3901en, 0xf6b577e97n, 0x520602f5an, 0xb5119492en, 0x48e299ab7n, 0xb79f5737an,
  0xa814c683en, 0x2da900583n, 0xd4aba4797n, 0x982a0e65cn, 0xf480ccc15n, 0x0b20ea732n,
  0xa9506710an, 0x0486e2ee1n, 0xb0a972615n, 0xe73f3a257n, 0x17e205b98n, 0xec9ab2b24n,
  0xd9339e076n, 0xeb8874f99n, 0x9420a55ccn, 0xe364ff992n,
];

export const ARUCO_DICTIONARY_IDS: readonly ArucoDictionaryId[] = [
  '4x4_50',
  '5x5_100',
  '6x6_250',
  'apriltag_36h11',
];

export const ARUCO_DICTIONARIES: Readonly<Record<ArucoDictionaryId, ArucoDictionarySpec>> = {
  '4x4_50': {
    id: '4x4_50',
    label: 'ArUco 4×4 (50)',
    opencvName: 'DICT_4X4_50',
    markerBits: DICT_4X4_DATA_BITS_SIDE,
    markerCount: DICT_4X4_50_CODES.length,
    codes: DICT_4X4_50_CODES,
  },
  '5x5_100': {
    id: '5x5_100',
    label: 'ArUco 5×5 (100)',
    opencvName: 'DICT_5X5_100',
    markerBits: DICT_5X5_DATA_BITS_SIDE,
    markerCount: DICT_5X5_100_CODES.length,
    codes: DICT_5X5_100_CODES,
  },
  '6x6_250': {
    id: '6x6_250',
    label: 'ArUco 6×6 (250)',
    opencvName: 'DICT_6X6_250',
    markerBits: DICT_6X6_DATA_BITS_SIDE,
    markerCount: DICT_6X6_250_CODES.length,
    codes: DICT_6X6_250_CODES,
  },
  apriltag_36h11: {
    id: 'apriltag_36h11',
    label: 'AprilTag 36h11 (100)',
    opencvName: 'DICT_APRILTAG_36h11',
    markerBits: DICT_6X6_DATA_BITS_SIDE,
    markerCount: DICT_APRILTAG_36H11_CODES.length,
    codes: DICT_APRILTAG_36H11_CODES,
  },
};

export function isArucoDictionaryId(value: string): value is ArucoDictionaryId {
  return Object.prototype.hasOwnProperty.call(ARUCO_DICTIONARIES, value);
}

export function getArucoDictionary(id: ArucoDictionaryId): ArucoDictionarySpec {
  if (typeof id !== 'string' || !isArucoDictionaryId(id)) {
    throw new Error(
      `Unsupported ArUco dictionary "${String(id)}"; expected one of ${ARUCO_DICTIONARY_IDS.join(', ')}.`,
    );
  }
  return ARUCO_DICTIONARIES[id];
}

/**
 * Returns whether the inner data cell at (row, col) of markerId in dictionary is white (true)
 * or black (false), matching OpenCV cv2.aruco.generateImageMarker(dict, id, bits + 2)[1:-1, 1:-1].
 */
export function getArucoMarkerBit(
  dictionary: ArucoDictionaryId,
  markerId: number,
  row: number,
  col: number,
): boolean {
  const dict = getArucoDictionary(dictionary);
  if (!Number.isInteger(markerId) || markerId < 0 || markerId >= dict.markerCount) {
    throw new Error(
      `Marker ID ${String(markerId)} out of range for ${dict.opencvName} (0..${dict.markerCount - 1}).`,
    );
  }
  if (
    !Number.isInteger(row) ||
    !Number.isInteger(col) ||
    row < 0 ||
    row >= dict.markerBits ||
    col < 0 ||
    col >= dict.markerBits
  ) {
    throw new Error(
      `Marker bit coordinate (${String(row)}, ${String(col)}) out of range for ${dict.markerBits}x${dict.markerBits} grid.`,
    );
  }
  const totalBits = dict.markerBits * dict.markerBits;
  const bitIndex = row * dict.markerBits + col;
  const code = dict.codes[markerId];
  return ((code >> BigInt(totalBits - 1 - bitIndex)) & 1n) === 1n;
}

/**
 * Returns the row-major (markerBits x markerBits) inner data bit matrix for markerId:
 * true = white cell, false = black cell.
 */
export function getArucoMarkerBitMatrix(
  dictionary: ArucoDictionaryId,
  markerId: number,
): boolean[][] {
  const dict = getArucoDictionary(dictionary);
  if (!Number.isInteger(markerId) || markerId < 0 || markerId >= dict.markerCount) {
    throw new Error(
      `Marker ID ${String(markerId)} out of range for ${dict.opencvName} (0..${dict.markerCount - 1}).`,
    );
  }
  const totalBits = dict.markerBits * dict.markerBits;
  const code = dict.codes[markerId];
  const matrix: boolean[][] = [];
  for (let r = 0; r < dict.markerBits; r++) {
    const rowBits: boolean[] = [];
    for (let c = 0; c < dict.markerBits; c++) {
      const bitIndex = r * dict.markerBits + c;
      rowBits.push(((code >> BigInt(totalBits - 1 - bitIndex)) & 1n) === 1n);
    }
    matrix.push(rowBits);
  }
  return matrix;
}
