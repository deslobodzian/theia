// Zero-dependency pure-TypeScript uncompressed PKZIP (STORE method 0) builder
// for packaging macOS CoreML model bundle folders (.mlpackage / .mlmodelc)
// selected via `<input type="file" webkitdirectory>` directly in the browser.
//
// Archive layout, filename validation, entry caps, and Unix file permissions
// are aligned with `server/model_store.hpp` and `server/model_store.cc`
// (`ValidateUploadFilename`, `ValidateZipArchiveBeforeExtract`, and
// `SaveUploadedModel` using `/usr/bin/unzip`).

import {MAX_MODEL_UPLOAD_BYTES} from '../types';

// PKZIP 2.0 record signatures (APPNOTE.TXT 4.3.7, 4.3.12, 4.3.16; little-endian).
export const ZIP_LOCAL_FILE_HEADER_SIG = 0x04034b50;
export const ZIP_CENTRAL_DIR_HEADER_SIG = 0x02014b50;
export const ZIP_EOCD_SIG = 0x06054b50;

// Fixed header byte sizes for non-ZIP64 classic PKZIP records (zero extra/comment bytes).
export const ZIP_LOCAL_HEADER_FIXED_BYTES = 30;
export const ZIP_CENTRAL_HEADER_FIXED_BYTES = 46;
export const ZIP_EOCD_FIXED_BYTES = 22;

// PKZIP version, flags, compression method, and Unix file mode attributes.
export const ZIP_VERSION_NEEDED = 20; // PKZIP 2.0 (directories + STORE)
export const ZIP_HOST_OS_UNIX = 3; // APPNOTE host OS 3 = Unix
export const ZIP_VERSION_MADE_BY_UNIX = (ZIP_HOST_OS_UNIX << 8) | ZIP_VERSION_NEEDED;
export const ZIP_FLAG_UTF8_FILENAME = 0x0800; // Language encoding flag (EFS: UTF-8 paths)
export const ZIP_METHOD_STORE = 0; // Uncompressed STORE (method 0)
// Unix regular file mode 0100644 (`-rw-r--r--`) in upper 16 bits of external attributes,
// matching `unzip -Z -s` regular-file checks in `server/model_store.cc`.
export const ZIP_UNIX_REGULAR_FILE_MODE = 0o100644;
export const ZIP_UNIX_REGULAR_FILE_ATTRS = (ZIP_UNIX_REGULAR_FILE_MODE << 16) >>> 0;

// Server-aligned model bundle limits (`server/model_store.hpp`).
export const MAX_MODEL_FILENAME_BYTES = 255; // POSIX NAME_MAX
export const MAX_MODEL_ZIP_ENTRIES = 4096; // Matches kMaxModelZipEntries
export const ZIP_MAX_ENTRIES_16BIT = 0xffff; // Standard non-ZIP64 16-bit entry count limit
export const ZIP_MAX_ARCHIVE_BYTES_32BIT = 0xffffffff; // Standard non-ZIP64 32-bit size/offset limit

// IEEE 802.3 CRC-32 constants.
const CRC32_POLYNOMIAL_REVERSED = 0xedb88320;
const CRC32_TABLE_SIZE = 256;
const CRC32_BITS_PER_BYTE = 8;
const CRC32_INIT = 0xffffffff;

// ASCII / filename validation constants (matches `server/model_store.cc`).
const MIN_PRINTABLE_ASCII = 0x20;
const ASCII_DEL = 0x7f;
const ASCII_UPPER_A = 0x41;
const ASCII_UPPER_Z = 0x5a;
const ASCII_LOWER_A = 0x61;
const ASCII_LOWER_Z = 0x7a;
const BYTE_MASK = 0xff;
const BYTES_PER_MIB = 1024 * 1024;
const MIB_SINGLE_DECIMAL_THRESHOLD = 10;
const ZIP_EXTENSION_SUFFIX = '.zip';
const SUPPORTED_BUNDLE_EXTENSIONS: readonly string[] = ['.mlpackage', '.mlmodelc'];
const SKIPPED_BUNDLE_BASENAME = '.DS_Store';
const SKIPPED_BUNDLE_DIR_SEGMENT = '__MACOSX';
const DISALLOWED_FILENAME_CHARS = new Set(['/', '\\', ':', '*', '?', '"', '<', '>', '|']);

// MS-DOS timestamp bounds, bit masks & bit shifts (APPNOTE.TXT 4.4.6).
const DOS_EPOCH_YEAR = 1980;
const DOS_MAX_YEAR = 2107;
const DOS_TIME_HOUR_SHIFT = 11;
const DOS_TIME_MINUTE_SHIFT = 5;
const DOS_TIME_SECONDS_DIVISOR = 2;
const DOS_TIME_5BIT_MASK = 0x1f;
const DOS_TIME_6BIT_MASK = 0x3f;
const DOS_DATE_YEAR_SHIFT = 9;
const DOS_DATE_MONTH_SHIFT = 5;
const DOS_DATE_7BIT_MASK = 0x7f;
const DOS_DATE_4BIT_MASK = 0x0f;
const DOS_DEFAULT_TIME = 0; // 00:00:00
const DOS_DEFAULT_DATE = (1 << DOS_DATE_MONTH_SHIFT) | 1; // 1980-01-01

// Little-endian byte offsets inside PKZIP Local File Header (30 fixed bytes).
const LFH_OFFSET_SIG = 0;
const LFH_OFFSET_VERSION_NEEDED = 4;
const LFH_OFFSET_FLAGS = 6;
const LFH_OFFSET_METHOD = 8;
const LFH_OFFSET_MOD_TIME = 10;
const LFH_OFFSET_MOD_DATE = 12;
const LFH_OFFSET_CRC32 = 14;
const LFH_OFFSET_COMP_SIZE = 18;
const LFH_OFFSET_UNCOMP_SIZE = 22;
const LFH_OFFSET_NAME_LEN = 26;
const LFH_OFFSET_EXTRA_LEN = 28;

// Little-endian byte offsets inside PKZIP Central Directory Header (46 fixed bytes).
const CDH_OFFSET_SIG = 0;
const CDH_OFFSET_VERSION_MADE_BY = 4;
const CDH_OFFSET_VERSION_NEEDED = 6;
const CDH_OFFSET_FLAGS = 8;
const CDH_OFFSET_METHOD = 10;
const CDH_OFFSET_MOD_TIME = 12;
const CDH_OFFSET_MOD_DATE = 14;
const CDH_OFFSET_CRC32 = 16;
const CDH_OFFSET_COMP_SIZE = 20;
const CDH_OFFSET_UNCOMP_SIZE = 24;
const CDH_OFFSET_NAME_LEN = 28;
const CDH_OFFSET_EXTRA_LEN = 30;
const CDH_OFFSET_COMMENT_LEN = 32;
const CDH_OFFSET_DISK_START = 34;
const CDH_OFFSET_INTERNAL_ATTRS = 36;
const CDH_OFFSET_EXTERNAL_ATTRS = 38;
const CDH_OFFSET_LOCAL_HEADER_OFFSET = 42;

// Little-endian byte offsets inside PKZIP End of Central Directory Record (22 fixed bytes).
const EOCD_OFFSET_SIG = 0;
const EOCD_OFFSET_DISK_NUM = 4;
const EOCD_OFFSET_CD_START_DISK = 6;
const EOCD_OFFSET_DISK_ENTRIES = 8;
const EOCD_OFFSET_TOTAL_ENTRIES = 10;
const EOCD_OFFSET_CD_SIZE = 12;
const EOCD_OFFSET_CD_OFFSET = 16;
const EOCD_OFFSET_COMMENT_LEN = 20;

const UTF8_ENCODER = new TextEncoder();

// Precomputed 256-entry IEEE 802.3 CRC-32 lookup table.
const CRC32_TABLE: Uint32Array = (() => {
  const table = new Uint32Array(CRC32_TABLE_SIZE);
  for (let i = 0; i < CRC32_TABLE_SIZE; i += 1) {
    let c = i;
    for (let bit = 0; bit < CRC32_BITS_PER_BYTE; bit += 1) {
      c = (c & 1) !== 0 ? (c >>> 1) ^ CRC32_POLYNOMIAL_REVERSED : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export interface ZipStoreEntry {
  /** Normalized POSIX relative path inside the archive (forward slashes only). */
  path: string;
  /** Raw uncompressed file payload bytes. */
  data: Uint8Array;
  /** Optional modification timestamp in milliseconds since Unix epoch. */
  lastModifiedMs?: number;
}

export interface BuildStoreZipOptions {
  /** Maximum total archive byte size (defaults to MAX_MODEL_UPLOAD_BYTES = 256 MiB). */
  maxArchiveBytes?: number;
  /** Maximum entry count (defaults to MAX_MODEL_ZIP_ENTRIES = 4096). */
  maxEntries?: number;
}

export interface PackageBundleOptions {
  /** Maximum packaged ZIP byte size (defaults to MAX_MODEL_UPLOAD_BYTES = 256 MiB). */
  maxZipBytes?: number;
  /** Maximum file entry count (defaults to MAX_MODEL_ZIP_ENTRIES = 4096). */
  maxEntries?: number;
}

/** Computes standard IEEE 802.3 CRC-32 (unsigned 32-bit integer). */
export function crc32(bytes: Uint8Array): number {
  let crc = CRC32_INIT;
  for (let i = 0; i < bytes.length; i += 1) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & BYTE_MASK] ^ (crc >>> CRC32_BITS_PER_BYTE);
  }
  return (crc ^ CRC32_INIT) >>> 0;
}

function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < MIN_PRINTABLE_ASCII || code === ASCII_DEL) {
      return true;
    }
  }
  return false;
}

function hasWindowsDrivePrefix(value: string): boolean {
  if (value.length < 2) return false;
  const first = value.charCodeAt(0);
  const isAsciiAlpha =
    (first >= ASCII_UPPER_A && first <= ASCII_UPPER_Z) ||
    (first >= ASCII_LOWER_A && first <= ASCII_LOWER_Z);
  return isAsciiAlpha && value.charAt(1) === ':';
}

function formatMib(bytes: number): string {
  const mib = bytes / BYTES_PER_MIB;
  return mib >= MIB_SINGLE_DECIMAL_THRESHOLD ? `${mib.toFixed(1)} MiB` : `${mib.toFixed(2)} MiB`;
}

/**
 * Validates and normalizes a ZIP archive entry path fail-closed.
 * Rejects leading `/`, trailing `/`, backslashes, drive prefixes, control characters,
 * empty path components (`a//b`), `.`, and `..`.
 */
export function normalizeZipEntryPath(rawPath: string): string {
  if (!rawPath) {
    throw new Error('Archive entry path is empty.');
  }
  if (hasControlChars(rawPath)) {
    throw new Error(`Archive entry path contains control characters: "${rawPath}".`);
  }
  if (rawPath.includes('\\')) {
    throw new Error(`Archive entry path cannot contain backslashes: "${rawPath}".`);
  }
  if (rawPath.startsWith('/')) {
    throw new Error(`Archive entry path cannot start with '/': "${rawPath}".`);
  }
  if (rawPath.endsWith('/')) {
    throw new Error(`Archive entry path cannot end with '/': "${rawPath}".`);
  }
  if (hasWindowsDrivePrefix(rawPath)) {
    throw new Error(`Archive entry path cannot contain a drive prefix: "${rawPath}".`);
  }

  const segments = rawPath.split('/');
  for (const seg of segments) {
    if (!seg) {
      throw new Error(`Archive entry path contains an empty component: "${rawPath}".`);
    }
    if (seg === '.' || seg === '..') {
      throw new Error(`Archive entry path contains traversal segment "${seg}": "${rawPath}".`);
    }
  }
  return segments.join('/');
}

/**
 * Validates that a selected folder name is a safe CoreML bundle directory name
 * ending in `.mlpackage` or `.mlmodelc` (matching `server/model_store.cc`).
 */
export function validateModelBundleDirName(dirName: string): string {
  if (!dirName) {
    throw new Error('Selected model folder name is empty.');
  }
  if (dirName.startsWith('.')) {
    throw new Error(`Hidden folder "${dirName}" is not allowed.`);
  }
  if (dirName.startsWith(' ') || dirName.endsWith(' ')) {
    throw new Error(`Folder name "${dirName}" cannot start or end with spaces.`);
  }
  if (dirName.includes('..')) {
    throw new Error(`Folder name "${dirName}" cannot contain '..'.`);
  }
  if (hasControlChars(dirName)) {
    throw new Error(`Folder name "${dirName}" contains control characters.`);
  }
  for (let i = 0; i < dirName.length; i += 1) {
    if (DISALLOWED_FILENAME_CHARS.has(dirName.charAt(i))) {
      throw new Error(
        `Folder name "${dirName}" contains disallowed character "${dirName.charAt(i)}".`,
      );
    }
  }

  const lower = dirName.toLowerCase();
  const matchedExt = SUPPORTED_BUNDLE_EXTENSIONS.find(
    (ext) => lower.endsWith(ext) && lower.length > ext.length,
  );
  if (!matchedExt) {
    throw new Error(
      `Selected folder "${dirName}" must end with .mlpackage or .mlmodelc.`,
    );
  }

  const zipNameBytes = UTF8_ENCODER.encode(`${dirName}${ZIP_EXTENSION_SUFFIX}`).byteLength;
  if (zipNameBytes > MAX_MODEL_FILENAME_BYTES) {
    throw new Error(
      `Packaged filename "${dirName}${ZIP_EXTENSION_SUFFIX}" exceeds the ${MAX_MODEL_FILENAME_BYTES}-byte limit.`,
    );
  }
  return dirName;
}

function encodeDosDateTime(lastModifiedMs?: number): {dosTime: number; dosDate: number} {
  if (typeof lastModifiedMs !== 'number' || !Number.isFinite(lastModifiedMs) || lastModifiedMs <= 0) {
    return {dosTime: DOS_DEFAULT_TIME, dosDate: DOS_DEFAULT_DATE};
  }
  const d = new Date(lastModifiedMs);
  const rawYear = d.getUTCFullYear();
  if (!Number.isFinite(rawYear)) {
    return {dosTime: DOS_DEFAULT_TIME, dosDate: DOS_DEFAULT_DATE};
  }
  const year = Math.min(DOS_MAX_YEAR, Math.max(DOS_EPOCH_YEAR, rawYear));
  const month = d.getUTCMonth() + 1;
  const day = d.getUTCDate();
  const hours = d.getUTCHours();
  const minutes = d.getUTCMinutes();
  const seconds = Math.floor(d.getUTCSeconds() / DOS_TIME_SECONDS_DIVISOR);

  const dosTime =
    ((hours & DOS_TIME_5BIT_MASK) << DOS_TIME_HOUR_SHIFT) |
    ((minutes & DOS_TIME_6BIT_MASK) << DOS_TIME_MINUTE_SHIFT) |
    (seconds & DOS_TIME_5BIT_MASK);
  const dosDate =
    (((year - DOS_EPOCH_YEAR) & DOS_DATE_7BIT_MASK) << DOS_DATE_YEAR_SHIFT) |
    ((month & DOS_DATE_4BIT_MASK) << DOS_DATE_MONTH_SHIFT) |
    (day & DOS_TIME_5BIT_MASK);
  return {dosTime, dosDate};
}

/**
 * Computes exact total byte size of an uncompressed STORE PKZIP archive
 * for the given entry path/payload byte lengths (including all headers and EOCD).
 */
export function estimateStoreZipBytes(
  entries: readonly {pathByteLength: number; dataByteLength: number}[],
): number {
  let totalBytes = ZIP_EOCD_FIXED_BYTES;
  for (const entry of entries) {
    totalBytes +=
      ZIP_LOCAL_HEADER_FIXED_BYTES +
      entry.pathByteLength +
      entry.dataByteLength +
      ZIP_CENTRAL_HEADER_FIXED_BYTES +
      entry.pathByteLength;
  }
  return totalBytes;
}

/**
 * Builds an uncompressed PKZIP (STORE method 0) archive in memory.
 * Validates paths, duplicate names, entry limits, and total byte size fail-closed.
 */
export function buildStoreZip(
  entries: readonly ZipStoreEntry[],
  options: BuildStoreZipOptions = {},
): Uint8Array<ArrayBuffer> {
  const maxArchiveBytes = options.maxArchiveBytes ?? MAX_MODEL_UPLOAD_BYTES;
  const maxEntries = options.maxEntries ?? MAX_MODEL_ZIP_ENTRIES;

  if (
    !Number.isFinite(maxArchiveBytes) ||
    maxArchiveBytes <= 0 ||
    maxArchiveBytes > ZIP_MAX_ARCHIVE_BYTES_32BIT
  ) {
    throw new Error('Invalid maxArchiveBytes limit for ZIP packaging.');
  }
  if (
    !Number.isFinite(maxEntries) ||
    maxEntries <= 0 ||
    maxEntries > ZIP_MAX_ENTRIES_16BIT
  ) {
    throw new Error('Invalid maxEntries limit for ZIP packaging.');
  }
  if (entries.length === 0) {
    throw new Error('Cannot build an empty ZIP archive.');
  }
  if (entries.length > maxEntries) {
    throw new Error(
      `Bundle contains ${entries.length} files, exceeding the maximum of ${maxEntries} ZIP entries.`,
    );
  }

  interface PreparedEntry {
    nameBytes: Uint8Array;
    data: Uint8Array;
    crc: number;
    dosTime: number;
    dosDate: number;
    localHeaderOffset: number;
  }

  const seenPaths = new Set<string>();
  const prepared: PreparedEntry[] = [];
  let localSectionBytes = 0;
  let centralDirBytes = 0;

  for (const rawEntry of entries) {
    const normalizedPath = normalizeZipEntryPath(rawEntry.path);
    if (seenPaths.has(normalizedPath)) {
      throw new Error(`Duplicate archive entry path: "${normalizedPath}".`);
    }
    seenPaths.add(normalizedPath);

    const nameBytes = UTF8_ENCODER.encode(normalizedPath);
    if (nameBytes.byteLength > ZIP_MAX_ENTRIES_16BIT) {
      throw new Error(`Archive entry path exceeds 65535 UTF-8 bytes: "${normalizedPath}".`);
    }

    const {dosTime, dosDate} = encodeDosDateTime(rawEntry.lastModifiedMs);
    prepared.push({
      nameBytes,
      data: rawEntry.data,
      crc: crc32(rawEntry.data),
      dosTime,
      dosDate,
      localHeaderOffset: localSectionBytes,
    });

    localSectionBytes +=
      ZIP_LOCAL_HEADER_FIXED_BYTES + nameBytes.byteLength + rawEntry.data.byteLength;
    centralDirBytes += ZIP_CENTRAL_HEADER_FIXED_BYTES + nameBytes.byteLength;
  }

  const totalArchiveBytes = localSectionBytes + centralDirBytes + ZIP_EOCD_FIXED_BYTES;
  if (totalArchiveBytes > maxArchiveBytes) {
    throw new Error(
      `Packaged ZIP (${formatMib(totalArchiveBytes)}) exceeds the ${formatMib(maxArchiveBytes)} upload limit.`,
    );
  }

  const out = new Uint8Array(totalArchiveBytes);
  const view = new DataView(out.buffer);
  let cursor = 0;

  // 1. Local File Headers + raw STORE file payloads
  for (const entry of prepared) {
    view.setUint32(cursor + LFH_OFFSET_SIG, ZIP_LOCAL_FILE_HEADER_SIG, true);
    view.setUint16(cursor + LFH_OFFSET_VERSION_NEEDED, ZIP_VERSION_NEEDED, true);
    view.setUint16(cursor + LFH_OFFSET_FLAGS, ZIP_FLAG_UTF8_FILENAME, true);
    view.setUint16(cursor + LFH_OFFSET_METHOD, ZIP_METHOD_STORE, true);
    view.setUint16(cursor + LFH_OFFSET_MOD_TIME, entry.dosTime, true);
    view.setUint16(cursor + LFH_OFFSET_MOD_DATE, entry.dosDate, true);
    view.setUint32(cursor + LFH_OFFSET_CRC32, entry.crc, true);
    view.setUint32(cursor + LFH_OFFSET_COMP_SIZE, entry.data.byteLength, true);
    view.setUint32(cursor + LFH_OFFSET_UNCOMP_SIZE, entry.data.byteLength, true);
    view.setUint16(cursor + LFH_OFFSET_NAME_LEN, entry.nameBytes.byteLength, true);
    view.setUint16(cursor + LFH_OFFSET_EXTRA_LEN, 0, true);
    cursor += ZIP_LOCAL_HEADER_FIXED_BYTES;

    out.set(entry.nameBytes, cursor);
    cursor += entry.nameBytes.byteLength;

    out.set(entry.data, cursor);
    cursor += entry.data.byteLength;
  }

  // 2. Central Directory File Headers
  const centralDirOffset = cursor;
  for (const entry of prepared) {
    view.setUint32(cursor + CDH_OFFSET_SIG, ZIP_CENTRAL_DIR_HEADER_SIG, true);
    view.setUint16(cursor + CDH_OFFSET_VERSION_MADE_BY, ZIP_VERSION_MADE_BY_UNIX, true);
    view.setUint16(cursor + CDH_OFFSET_VERSION_NEEDED, ZIP_VERSION_NEEDED, true);
    view.setUint16(cursor + CDH_OFFSET_FLAGS, ZIP_FLAG_UTF8_FILENAME, true);
    view.setUint16(cursor + CDH_OFFSET_METHOD, ZIP_METHOD_STORE, true);
    view.setUint16(cursor + CDH_OFFSET_MOD_TIME, entry.dosTime, true);
    view.setUint16(cursor + CDH_OFFSET_MOD_DATE, entry.dosDate, true);
    view.setUint32(cursor + CDH_OFFSET_CRC32, entry.crc, true);
    view.setUint32(cursor + CDH_OFFSET_COMP_SIZE, entry.data.byteLength, true);
    view.setUint32(cursor + CDH_OFFSET_UNCOMP_SIZE, entry.data.byteLength, true);
    view.setUint16(cursor + CDH_OFFSET_NAME_LEN, entry.nameBytes.byteLength, true);
    view.setUint16(cursor + CDH_OFFSET_EXTRA_LEN, 0, true);
    view.setUint16(cursor + CDH_OFFSET_COMMENT_LEN, 0, true);
    view.setUint16(cursor + CDH_OFFSET_DISK_START, 0, true);
    view.setUint16(cursor + CDH_OFFSET_INTERNAL_ATTRS, 0, true);
    view.setUint32(cursor + CDH_OFFSET_EXTERNAL_ATTRS, ZIP_UNIX_REGULAR_FILE_ATTRS, true);
    view.setUint32(cursor + CDH_OFFSET_LOCAL_HEADER_OFFSET, entry.localHeaderOffset, true);
    cursor += ZIP_CENTRAL_HEADER_FIXED_BYTES;

    out.set(entry.nameBytes, cursor);
    cursor += entry.nameBytes.byteLength;
  }

  // 3. End of Central Directory Record
  view.setUint32(cursor + EOCD_OFFSET_SIG, ZIP_EOCD_SIG, true);
  view.setUint16(cursor + EOCD_OFFSET_DISK_NUM, 0, true);
  view.setUint16(cursor + EOCD_OFFSET_CD_START_DISK, 0, true);
  view.setUint16(cursor + EOCD_OFFSET_DISK_ENTRIES, prepared.length, true);
  view.setUint16(cursor + EOCD_OFFSET_TOTAL_ENTRIES, prepared.length, true);
  view.setUint32(cursor + EOCD_OFFSET_CD_SIZE, centralDirBytes, true);
  view.setUint32(cursor + EOCD_OFFSET_CD_OFFSET, centralDirOffset, true);
  view.setUint16(cursor + EOCD_OFFSET_COMMENT_LEN, 0, true);

  return out;
}

function shouldSkipMacMetadataEntry(innerSegments: readonly string[]): boolean {
  if (innerSegments.length === 0) return false;
  const basename = innerSegments[innerSegments.length - 1];
  if (basename === SKIPPED_BUNDLE_BASENAME) return true;
  return innerSegments.some((seg) => seg === SKIPPED_BUNDLE_DIR_SEGMENT);
}

/**
 * Packages a `FileList` / `File[]` from `<input type="file" webkitdirectory>`
 * into a `<bundleName>.mlpackage.zip` or `<bundleName>.mlmodelc.zip` `File`
 * ready for `POST /api/models/upload`.
 */
export async function packageModelBundleDirectory(
  fileList: FileList | readonly File[],
  options: PackageBundleOptions = {},
): Promise<File> {
  const maxZipBytes = options.maxZipBytes ?? MAX_MODEL_UPLOAD_BYTES;
  const maxEntries = options.maxEntries ?? MAX_MODEL_ZIP_ENTRIES;
  if (
    !Number.isFinite(maxZipBytes) ||
    maxZipBytes <= 0 ||
    maxZipBytes > ZIP_MAX_ARCHIVE_BYTES_32BIT
  ) {
    throw new Error('Invalid maxZipBytes limit for bundle packaging.');
  }
  if (
    !Number.isFinite(maxEntries) ||
    maxEntries <= 0 ||
    maxEntries > ZIP_MAX_ENTRIES_16BIT
  ) {
    throw new Error('Invalid maxEntries limit for bundle packaging.');
  }
  const files = Array.from(fileList);

  if (files.length === 0) {
    throw new Error('Selected folder is empty. Choose a .mlpackage or .mlmodelc folder.');
  }

  let bundleDirName: string | null = null;
  const selected: Array<{path: string; pathByteLength: number; file: File}> = [];
  const seenPaths = new Set<string>();

  for (const file of files) {
    const rawRelPath =
      typeof file.webkitRelativePath === 'string' ? file.webkitRelativePath : '';
    if (!rawRelPath) {
      throw new Error(
        'Selected files are missing folder paths. Choose a .mlpackage or .mlmodelc folder.',
      );
    }

    // Validate path safety FIRST before skipping macOS metadata so traversal cannot hide behind .DS_Store.
    const normalizedPath = normalizeZipEntryPath(rawRelPath);
    const segments = normalizedPath.split('/');
    if (segments.length < 2) {
      throw new Error(
        `Selected entry "${normalizedPath}" is not inside a .mlpackage or .mlmodelc folder.`,
      );
    }

    const topDir = segments[0];
    if (bundleDirName === null) {
      bundleDirName = validateModelBundleDirName(topDir);
    } else if (topDir !== bundleDirName) {
      throw new Error(
        'Selected folder must contain a single .mlpackage or .mlmodelc bundle directory.',
      );
    }

    const innerSegments = segments.slice(1);
    if (shouldSkipMacMetadataEntry(innerSegments)) {
      continue;
    }

    if (seenPaths.has(normalizedPath)) {
      throw new Error(`Duplicate file path inside bundle: "${normalizedPath}".`);
    }
    seenPaths.add(normalizedPath);

    if (!Number.isFinite(file.size) || file.size < 0) {
      throw new Error(`Invalid file size for "${normalizedPath}".`);
    }

    selected.push({
      path: normalizedPath,
      pathByteLength: UTF8_ENCODER.encode(normalizedPath).byteLength,
      file,
    });
  }

  if (bundleDirName === null || selected.length === 0) {
    throw new Error(
      bundleDirName
        ? `Selected bundle "${bundleDirName}" contains no model files.`
        : 'Selected folder contains no model files.',
    );
  }

  if (selected.length > maxEntries) {
    throw new Error(
      `Bundle "${bundleDirName}" contains ${selected.length} files, exceeding the ${maxEntries}-entry safety limit.`,
    );
  }

  // Deterministic lexicographical archive order.
  selected.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));

  // Pre-check total ZIP size (including headers + EOCD) before reading large buffers into memory.
  const estimatedBytes = estimateStoreZipBytes(
    selected.map((s) => ({
      pathByteLength: s.pathByteLength,
      dataByteLength: s.file.size,
    })),
  );
  if (estimatedBytes > maxZipBytes) {
    throw new Error(
      `Packaged bundle "${bundleDirName}${ZIP_EXTENSION_SUFFIX}" (${formatMib(estimatedBytes)}) exceeds the ${formatMib(maxZipBytes)} upload limit.`,
    );
  }

  const entries: ZipStoreEntry[] = [];
  for (const item of selected) {
    const buffer = await item.file.arrayBuffer();
    entries.push({
      path: item.path,
      data: new Uint8Array(buffer),
      lastModifiedMs: item.file.lastModified,
    });
  }

  const zipBytes = buildStoreZip(entries, {
    maxArchiveBytes: maxZipBytes,
    maxEntries,
  });

  return new File([zipBytes], `${bundleDirName}${ZIP_EXTENSION_SUFFIX}`, {
    type: 'application/zip',
  });
}
