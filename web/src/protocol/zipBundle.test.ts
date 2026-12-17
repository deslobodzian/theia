import {describe, expect, it} from 'vitest';
import {MAX_MODEL_UPLOAD_BYTES} from '../types';
import {
  buildStoreZip,
  crc32,
  estimateStoreZipBytes,
  normalizeZipEntryPath,
  packageModelBundleDirectory,
  validateModelBundleDirName,
  ZIP_CENTRAL_DIR_HEADER_SIG,
  ZIP_CENTRAL_HEADER_FIXED_BYTES,
  ZIP_EOCD_FIXED_BYTES,
  ZIP_EOCD_SIG,
  ZIP_FLAG_UTF8_FILENAME,
  ZIP_LOCAL_FILE_HEADER_SIG,
  ZIP_LOCAL_HEADER_FIXED_BYTES,
  ZIP_METHOD_STORE,
  ZIP_UNIX_REGULAR_FILE_ATTRS,
  ZIP_VERSION_MADE_BY_UNIX,
  ZIP_VERSION_NEEDED,
} from './zipBundle';

const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder();

interface ParsedZipEntry {
  path: string;
  data: Uint8Array;
  crc: number;
  method: number;
  flags: number;
  versionMadeBy: number;
  versionNeeded: number;
  externalAttrs: number;
  localHeaderOffset: number;
  dosTime: number;
  dosDate: number;
}

/** Independent strict PKZIP parser used in tests to verify wire-level compliance. */
function parseStoreZip(bytes: Uint8Array): {
  entries: ParsedZipEntry[];
  centralDirOffset: number;
  centralDirSize: number;
} {
  expect(bytes.byteLength).toBeGreaterThanOrEqual(ZIP_EOCD_FIXED_BYTES);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const eocdOffset = bytes.byteLength - ZIP_EOCD_FIXED_BYTES;
  expect(view.getUint32(eocdOffset, true)).toBe(ZIP_EOCD_SIG);
  expect(view.getUint16(eocdOffset + 4, true)).toBe(0);
  expect(view.getUint16(eocdOffset + 6, true)).toBe(0);
  const diskEntries = view.getUint16(eocdOffset + 8, true);
  const totalEntries = view.getUint16(eocdOffset + 10, true);
  expect(diskEntries).toBe(totalEntries);
  const centralDirSize = view.getUint32(eocdOffset + 12, true);
  const centralDirOffset = view.getUint32(eocdOffset + 16, true);
  expect(view.getUint16(eocdOffset + 20, true)).toBe(0);
  expect(centralDirOffset + centralDirSize).toBe(eocdOffset);

  const entries: ParsedZipEntry[] = [];
  let cdCursor = centralDirOffset;
  for (let i = 0; i < totalEntries; i += 1) {
    expect(view.getUint32(cdCursor, true)).toBe(ZIP_CENTRAL_DIR_HEADER_SIG);
    const versionMadeBy = view.getUint16(cdCursor + 4, true);
    const versionNeeded = view.getUint16(cdCursor + 6, true);
    const flags = view.getUint16(cdCursor + 8, true);
    const method = view.getUint16(cdCursor + 10, true);
    const dosTime = view.getUint16(cdCursor + 12, true);
    const dosDate = view.getUint16(cdCursor + 14, true);
    const crc = view.getUint32(cdCursor + 16, true);
    const compSize = view.getUint32(cdCursor + 20, true);
    const uncompSize = view.getUint32(cdCursor + 24, true);
    const nameLen = view.getUint16(cdCursor + 28, true);
    const extraLen = view.getUint16(cdCursor + 30, true);
    const commentLen = view.getUint16(cdCursor + 32, true);
    const externalAttrs = view.getUint32(cdCursor + 38, true);
    const localHeaderOffset = view.getUint32(cdCursor + 42, true);

    expect(compSize).toBe(uncompSize);
    expect(extraLen).toBe(0);
    expect(commentLen).toBe(0);

    const cdNameStart = cdCursor + ZIP_CENTRAL_HEADER_FIXED_BYTES;
    const cdPath = UTF8_DECODER.decode(bytes.subarray(cdNameStart, cdNameStart + nameLen));
    cdCursor = cdNameStart + nameLen;

    // Cross-check the matching Local File Header at localHeaderOffset
    expect(view.getUint32(localHeaderOffset, true)).toBe(ZIP_LOCAL_FILE_HEADER_SIG);
    expect(view.getUint16(localHeaderOffset + 4, true)).toBe(versionNeeded);
    expect(view.getUint16(localHeaderOffset + 6, true)).toBe(flags);
    expect(view.getUint16(localHeaderOffset + 8, true)).toBe(method);
    expect(view.getUint16(localHeaderOffset + 10, true)).toBe(dosTime);
    expect(view.getUint16(localHeaderOffset + 12, true)).toBe(dosDate);
    expect(view.getUint32(localHeaderOffset + 14, true)).toBe(crc);
    expect(view.getUint32(localHeaderOffset + 18, true)).toBe(compSize);
    expect(view.getUint32(localHeaderOffset + 22, true)).toBe(uncompSize);
    const lfhNameLen = view.getUint16(localHeaderOffset + 26, true);
    const lfhExtraLen = view.getUint16(localHeaderOffset + 28, true);
    expect(lfhNameLen).toBe(nameLen);
    expect(lfhExtraLen).toBe(0);

    const lfhNameStart = localHeaderOffset + ZIP_LOCAL_HEADER_FIXED_BYTES;
    const lfhPath = UTF8_DECODER.decode(bytes.subarray(lfhNameStart, lfhNameStart + lfhNameLen));
    expect(lfhPath).toBe(cdPath);

    const dataStart = lfhNameStart + lfhNameLen;
    const data = bytes.subarray(dataStart, dataStart + uncompSize);
    expect(crc32(data)).toBe(crc);

    entries.push({
      path: cdPath,
      data,
      crc,
      method,
      flags,
      versionMadeBy,
      versionNeeded,
      externalAttrs,
      localHeaderOffset,
      dosTime,
      dosDate,
    });
  }
  expect(cdCursor).toBe(eocdOffset);

  return {entries, centralDirOffset, centralDirSize};
}

function makeDirectoryFile(
  relativePath: string,
  content: string | Uint8Array,
  lastModified = Date.UTC(2026, 3, 15, 12, 30, 10),
): File {
  const bytes = typeof content === 'string' ? UTF8_ENCODER.encode(content) : content;
  const basename = relativePath.split('/').pop() || 'file.bin';
  const file = new File([bytes as BlobPart], basename, {lastModified});
  Object.defineProperty(file, 'webkitRelativePath', {
    value: relativePath,
    configurable: true,
  });
  return file;
}

describe('zipBundle pure-TypeScript PKZIP STORE builder', () => {
  it('computes IEEE 802.3 CRC-32 matching standard test vectors', () => {
    expect(crc32(new Uint8Array(0))).toBe(0x00000000);
    expect(crc32(UTF8_ENCODER.encode('123456789'))).toBe(0xcbf43926);
    expect(crc32(UTF8_ENCODER.encode('Theia CoreML Vision'))).toBe(
      crc32(UTF8_ENCODER.encode('Theia CoreML Vision')),
    );
  });

  it('builds a spec-compliant uncompressed PKZIP archive with valid headers, Unix attrs, CRC-32, and payloads', () => {
    const manifestBytes = UTF8_ENCODER.encode('{"fileFormatVersion":"1.0.0"}');
    const weightsBytes = new Uint8Array([0x00, 0x11, 0x22, 0x33, 0xfe, 0xff]);
    const emptyBytes = new Uint8Array(0);
    const ts = Date.UTC(2026, 3, 15, 14, 22, 16);

    const zip = buildStoreZip([
      {path: 'Test.mlpackage/Manifest.json', data: manifestBytes, lastModifiedMs: ts},
      {path: 'Test.mlpackage/Data/weights/weight.bin', data: weightsBytes, lastModifiedMs: ts},
      {path: 'Test.mlpackage/Data/empty.marker', data: emptyBytes},
    ]);

    const expectedBytes = estimateStoreZipBytes([
      {
        pathByteLength: UTF8_ENCODER.encode('Test.mlpackage/Manifest.json').byteLength,
        dataByteLength: manifestBytes.byteLength,
      },
      {
        pathByteLength: UTF8_ENCODER.encode('Test.mlpackage/Data/weights/weight.bin').byteLength,
        dataByteLength: weightsBytes.byteLength,
      },
      {
        pathByteLength: UTF8_ENCODER.encode('Test.mlpackage/Data/empty.marker').byteLength,
        dataByteLength: emptyBytes.byteLength,
      },
    ]);
    expect(zip.byteLength).toBe(expectedBytes);

    const parsed = parseStoreZip(zip);
    expect(parsed.entries).toHaveLength(3);

    expect(parsed.entries[0].path).toBe('Test.mlpackage/Manifest.json');
    expect(parsed.entries[0].data).toEqual(manifestBytes);
    expect(parsed.entries[0].method).toBe(ZIP_METHOD_STORE);
    expect(parsed.entries[0].flags).toBe(ZIP_FLAG_UTF8_FILENAME);
    expect(parsed.entries[0].versionMadeBy).toBe(ZIP_VERSION_MADE_BY_UNIX);
    expect(parsed.entries[0].versionNeeded).toBe(ZIP_VERSION_NEEDED);
    expect(parsed.entries[0].externalAttrs).toBe(ZIP_UNIX_REGULAR_FILE_ATTRS);
    expect(parsed.entries[0].localHeaderOffset).toBe(0);
    // 2026-04-15 14:22:16 UTC -> DOS date ((46 << 9) | (4 << 5) | 15), time ((14 << 11) | (22 << 5) | 8)
    expect(parsed.entries[0].dosDate).toBe((46 << 9) | (4 << 5) | 15);
    expect(parsed.entries[0].dosTime).toBe((14 << 11) | (22 << 5) | 8);

    expect(parsed.entries[1].path).toBe('Test.mlpackage/Data/weights/weight.bin');
    expect(parsed.entries[1].data).toEqual(weightsBytes);

    expect(parsed.entries[2].path).toBe('Test.mlpackage/Data/empty.marker');
    expect(parsed.entries[2].data.byteLength).toBe(0);
    expect(parsed.entries[2].crc).toBe(0);
  });

  it('packages a .mlpackage directory cleanly, skips .DS_Store and __MACOSX, and preserves deterministic nested paths', async () => {
    const files = [
      makeDirectoryFile(
        'DepthAnythingV2SmallF16.mlpackage/Data/com.apple.CoreML/weights/weight.bin',
        new Uint8Array([9, 8, 7, 6, 5]),
      ),
      makeDirectoryFile('DepthAnythingV2SmallF16.mlpackage/.DS_Store', 'finder-junk'),
      makeDirectoryFile(
        'DepthAnythingV2SmallF16.mlpackage/Data/com.apple.CoreML/.DS_Store',
        'nested-finder-junk',
      ),
      makeDirectoryFile(
        'DepthAnythingV2SmallF16.mlpackage/__MACOSX/._Manifest.json',
        'appledouble-junk',
      ),
      makeDirectoryFile(
        'DepthAnythingV2SmallF16.mlpackage/Manifest.json',
        '{"rootModelIdentifier":"model"}',
      ),
      makeDirectoryFile(
        'DepthAnythingV2SmallF16.mlpackage/Data/com.apple.CoreML/model.mlmodel',
        new Uint8Array([1, 2, 3, 4]),
      ),
    ];

    const zipFile = await packageModelBundleDirectory(files);
    expect(zipFile.name).toBe('DepthAnythingV2SmallF16.mlpackage.zip');
    expect(zipFile.type).toBe('application/zip');

    const parsed = parseStoreZip(new Uint8Array(await zipFile.arrayBuffer()));
    expect(parsed.entries.map((e) => e.path)).toEqual([
      'DepthAnythingV2SmallF16.mlpackage/Data/com.apple.CoreML/model.mlmodel',
      'DepthAnythingV2SmallF16.mlpackage/Data/com.apple.CoreML/weights/weight.bin',
      'DepthAnythingV2SmallF16.mlpackage/Manifest.json',
    ]);
    expect(parsed.entries[0].data).toEqual(new Uint8Array([1, 2, 3, 4]));
    expect(parsed.entries[1].data).toEqual(new Uint8Array([9, 8, 7, 6, 5]));
    expect(UTF8_DECODER.decode(parsed.entries[2].data)).toBe(
      '{"rootModelIdentifier":"model"}',
    );
  });

  it('packages .mlmodelc folders case-insensitively', async () => {
    const files = [
      makeDirectoryFile('CompiledDet.MLMODELC/coremldata.bin', new Uint8Array([42, 43])),
      makeDirectoryFile('CompiledDet.MLMODELC/metadata.json', '{"spec":1}'),
    ];
    const zipFile = await packageModelBundleDirectory(files);
    expect(zipFile.name).toBe('CompiledDet.MLMODELC.zip');
    const parsed = parseStoreZip(new Uint8Array(await zipFile.arrayBuffer()));
    expect(parsed.entries.map((e) => e.path)).toEqual([
      'CompiledDet.MLMODELC/coremldata.bin',
      'CompiledDet.MLMODELC/metadata.json',
    ]);
  });

  it('rejects unsupported folder extensions and unsafe bundle folder names matching server/model_store.cc', async () => {
    expect(() => validateModelBundleDirName('yolov8n.mlpackage')).not.toThrow();
    expect(() => validateModelBundleDirName('yolov8n.mlmodelc')).not.toThrow();

    const badNames = [
      '',
      '.mlpackage',
      '.hidden.mlpackage',
      ' leading.mlpackage',
      'trailing.mlpackage ',
      'bad..name.mlpackage',
      'bad:name.mlpackage',
      'bad\nname.mlpackage',
      'random_folder',
      'model.onnx',
      'model.mlpackage.zip',
      `${'a'.repeat(250)}.mlpackage`,
    ];
    for (const name of badNames) {
      expect(() => validateModelBundleDirName(name), `expected reject for "${name}"`).toThrow();
    }

    await expect(
      packageModelBundleDirectory([makeDirectoryFile('not_a_bundle/Manifest.json', '{}')]),
    ).rejects.toThrow(/\.mlpackage or \.mlmodelc/i);

    await expect(
      packageModelBundleDirectory([
        makeDirectoryFile('models/DepthAnythingV2SmallF16.mlpackage/Manifest.json', '{}'),
      ]),
    ).rejects.toThrow(/\.mlpackage or \.mlmodelc/i);
  });

  it('fails closed on path traversal, leading slash, empty components, backslashes, control chars, and mixed folders', async () => {
    const badPaths = [
      '',
      '/etc/passwd',
      'Model.mlpackage/',
      'Model.mlpackage//Manifest.json',
      'Model.mlpackage/../escape.txt',
      'Model.mlpackage/./Manifest.json',
      'Model.mlpackage\\Manifest.json',
      'C:Model.mlpackage/Manifest.json',
      'Model.mlpackage/bad\x00name.bin',
      'Model.mlpackage/bad\x7fname.bin',
    ];
    for (const bad of badPaths) {
      expect(() => normalizeZipEntryPath(bad), `expected reject for "${bad}"`).toThrow();
    }

    // Traversal cannot bypass validation by targeting .DS_Store
    await expect(
      packageModelBundleDirectory([makeDirectoryFile('Model.mlpackage/../.DS_Store', 'x')]),
    ).rejects.toThrow(/traversal/i);

    // Mixed top-level directories rejected
    await expect(
      packageModelBundleDirectory([
        makeDirectoryFile('One.mlpackage/Manifest.json', '{}'),
        makeDirectoryFile('Two.mlpackage/Manifest.json', '{}'),
      ]),
    ).rejects.toThrow(/single \.mlpackage or \.mlmodelc/i);

    // Folder with only .DS_Store rejected as empty
    await expect(
      packageModelBundleDirectory([makeDirectoryFile('Empty.mlpackage/.DS_Store', 'junk')]),
    ).rejects.toThrow(/contains no model files/i);

    // Empty FileList rejected
    await expect(packageModelBundleDirectory([])).rejects.toThrow(/empty/i);

    // File missing webkitRelativePath rejected
    await expect(
      packageModelBundleDirectory([new File(['abc'], 'Manifest.json')]),
    ).rejects.toThrow(/missing folder paths/i);

    // Duplicate entry rejected in buildStoreZip
    expect(() =>
      buildStoreZip([
        {path: 'A.mlpackage/Manifest.json', data: new Uint8Array([1])},
        {path: 'A.mlpackage/Manifest.json', data: new Uint8Array([2])},
      ]),
    ).toThrow(/Duplicate archive entry/i);
  });

  it('enforces the upload size cap including ZIP headers and fails closed before reading >256 MiB bundles', async () => {
    const payload = new Uint8Array(64);
    const singleFile = makeDirectoryFile('Tiny.mlpackage/weights.bin', payload);
    const exactZipSize = estimateStoreZipBytes([
      {
        pathByteLength: UTF8_ENCODER.encode('Tiny.mlpackage/weights.bin').byteLength,
        dataByteLength: payload.byteLength,
      },
    ]);

    // Exactly at cap succeeds
    const okZip = await packageModelBundleDirectory([singleFile], {
      maxZipBytes: exactZipSize,
    });
    expect(okZip.size).toBe(exactZipSize);

    // Even 1 byte over cap (because of ZIP header overhead!) fails closed
    await expect(
      packageModelBundleDirectory([singleFile], {maxZipBytes: exactZipSize - 1}),
    ).rejects.toThrow(/exceeds the .* upload limit/i);

    // Default 256 MiB cap rejects oversized File metadata upfront without calling arrayBuffer()
    let arrayBufferCalled = false;
    const hugeFakeFile = new File([new Uint8Array(1)], 'weight.bin');
    Object.defineProperty(hugeFakeFile, 'webkitRelativePath', {
      value: 'HugeModel.mlpackage/Data/weights/weight.bin',
    });
    Object.defineProperty(hugeFakeFile, 'size', {
      value: MAX_MODEL_UPLOAD_BYTES, // Payload alone == 256 MiB -> + ZIP headers exceeds 256 MiB!
    });
    hugeFakeFile.arrayBuffer = async () => {
      arrayBufferCalled = true;
      return new ArrayBuffer(0);
    };

    await expect(packageModelBundleDirectory([hugeFakeFile])).rejects.toThrow(
      /exceeds the 256\.0 MiB upload limit/i,
    );
    expect(arrayBufferCalled).toBe(false);
  });
});
