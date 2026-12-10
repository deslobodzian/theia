import rebuilt2026FieldUrl from '../assets/fields/2026-rebuilt.webp';
import {
  inferFieldOriginConvention,
  type FieldImageSpec,
  type FieldOriginConvention,
  type FieldSpec,
} from '../types';

// Official WPILib 2026 FRC Rebuilt field graphic reference dimensions and active-field crop box
// from allwpilib 2026-rebuilt-welded.json / 2026-rebuilt.png (4196x2035 px).
// Bundled asset 2026-rebuilt.webp is exact 0.5x retina scale (2098x1018 px) with RED on left (-X),
// BLUE on right (+X), matching WPILib 2027 center-origin coordinates.
const REBUILT_2026_REF_WIDTH_PX = 4196;
const REBUILT_2026_REF_HEIGHT_PX = 2035;
const REBUILT_2026_CROP_TOP_PX = 121;
const REBUILT_2026_CROP_LEFT_PX = 254;
const REBUILT_2026_CROP_BOTTOM_PX = 1917;
const REBUILT_2026_CROP_RIGHT_PX = 3951;

export interface FieldGraphicCropRect {
  top_px: number;
  left_px: number;
  bottom_px: number;
  right_px: number;
}

export interface BundledFieldGraphicEntry {
  url: string;
  refWidthPx: number;
  refHeightPx: number;
  defaultCrop: FieldGraphicCropRect;
  nativeOrigin: FieldOriginConvention;
}

export interface ResolvedFieldGraphicCrop {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
  rotate180: boolean;
}

export interface LoadedFieldGraphic {
  image: CanvasImageSource;
  naturalWidth: number;
  naturalHeight: number;
}

const REBUILT_2026_GRAPHIC: BundledFieldGraphicEntry = {
  url: rebuilt2026FieldUrl,
  refWidthPx: REBUILT_2026_REF_WIDTH_PX,
  refHeightPx: REBUILT_2026_REF_HEIGHT_PX,
  defaultCrop: {
    top_px: REBUILT_2026_CROP_TOP_PX,
    left_px: REBUILT_2026_CROP_LEFT_PX,
    bottom_px: REBUILT_2026_CROP_BOTTOM_PX,
    right_px: REBUILT_2026_CROP_RIGHT_PX,
  },
  nativeOrigin: 'field_center',
};

const BUNDLED_FIELD_GRAPHICS_BY_FILENAME: Readonly<
  Record<string, BundledFieldGraphicEntry>
> = {
  '2026-rebuilt.png': REBUILT_2026_GRAPHIC,
  '2026-rebuilt.webp': REBUILT_2026_GRAPHIC,
};

const REBUILT_2026_NAME_PREFIX = '2026 frc rebuilt';

function normalizeImageBasename(path: string): string {
  const trimmed = path.trim();
  const slashIdx = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  return (slashIdx >= 0 ? trimmed.slice(slashIdx + 1) : trimmed).toLowerCase();
}

export function findBundledFieldGraphic(
  field: FieldSpec | null | undefined,
): BundledFieldGraphicEntry | null {
  if (!field) return null;
  const imgPath = field.field_image?.path;
  if (typeof imgPath === 'string' && imgPath.trim().length > 0) {
    const basename = normalizeImageBasename(imgPath);
    return BUNDLED_FIELD_GRAPHICS_BY_FILENAME[basename] ?? null;
  }
  const normName = field.name.trim().toLowerCase();
  if (normName.startsWith(REBUILT_2026_NAME_PREFIX)) {
    return REBUILT_2026_GRAPHIC;
  }
  return null;
}

function isValidCropSpec(
  crop: FieldImageSpec | null | undefined,
  refWidthPx: number,
  refHeightPx: number,
): crop is FieldImageSpec {
  if (!crop) return false;
  return (
    Number.isFinite(crop.left_px) &&
    Number.isFinite(crop.top_px) &&
    Number.isFinite(crop.right_px) &&
    Number.isFinite(crop.bottom_px) &&
    crop.left_px >= 0 &&
    crop.top_px >= 0 &&
    crop.right_px > crop.left_px &&
    crop.bottom_px > crop.top_px &&
    crop.right_px <= refWidthPx &&
    crop.bottom_px <= refHeightPx
  );
}

export function hasBundledFieldGraphic(
  field: FieldSpec | null | undefined,
): boolean {
  return findBundledFieldGraphic(field) !== null;
}

/**
 * Resolves the source pixel crop rectangle and 180-degree rotation flag for drawing
 * a bundled field graphic aligned to the active field coordinate convention.
 * Crop coordinates in WPILib JSONs are expressed in the official reference image resolution
 * and scaled proportionally to the decoded asset's natural pixel dimensions.
 */
export function resolveFieldGraphicCrop(
  field: FieldSpec | null | undefined,
  naturalWidthPx: number,
  naturalHeightPx: number,
): ResolvedFieldGraphicCrop | null {
  const entry = findBundledFieldGraphic(field);
  if (!entry) return null;
  if (
    !Number.isFinite(naturalWidthPx) ||
    !Number.isFinite(naturalHeightPx) ||
    naturalWidthPx <= 0 ||
    naturalHeightPx <= 0
  ) {
    return null;
  }

  const crop = isValidCropSpec(
    field?.field_image,
    entry.refWidthPx,
    entry.refHeightPx,
  )
    ? field.field_image
    : entry.defaultCrop;

  const scaleX = naturalWidthPx / entry.refWidthPx;
  const scaleY = naturalHeightPx / entry.refHeightPx;
  const sx = Math.max(0, crop.left_px * scaleX);
  const sy = Math.max(0, crop.top_px * scaleY);
  const sw = Math.min(naturalWidthPx - sx, (crop.right_px - crop.left_px) * scaleX);
  const sh = Math.min(naturalHeightPx - sy, (crop.bottom_px - crop.top_px) * scaleY);
  if (sw <= 0 || sh <= 0) return null;

  const fieldOrigin = inferFieldOriginConvention(field);
  return {
    sx,
    sy,
    sw,
    sh,
    rotate180: fieldOrigin !== entry.nativeOrigin,
  };
}

interface CachedGraphicRecord {
  img: HTMLImageElement;
  loaded: boolean;
  failed: boolean;
  listeners: Set<() => void>;
}

const fieldGraphicCache = new Map<string, CachedGraphicRecord>();

/**
 * Browser-safe cached field graphic loader.
 * Returns the decoded image synchronously once cached; otherwise initiates background load
 * and invokes optional `onLoad` once decoding completes so the canvas can repaint immediately.
 */
export function getLoadedFieldGraphic(
  field: FieldSpec | null | undefined,
  onLoad?: () => void,
): LoadedFieldGraphic | null {
  const entry = findBundledFieldGraphic(field);
  if (!entry) return null;
  if (typeof Image === 'undefined') return null;

  let record = fieldGraphicCache.get(entry.url);
  if (record) {
    if (record.loaded && record.img.naturalWidth > 0 && record.img.naturalHeight > 0) {
      return {
        image: record.img,
        naturalWidth: record.img.naturalWidth,
        naturalHeight: record.img.naturalHeight,
      };
    }
    if (!record.failed && onLoad) {
      record.listeners.add(onLoad);
    }
    return null;
  }

  const img = new Image();
  record = {
    img,
    loaded: false,
    failed: false,
    listeners: new Set<() => void>(),
  };
  if (onLoad) {
    record.listeners.add(onLoad);
  }
  fieldGraphicCache.set(entry.url, record);

  const activeRecord = record;
  img.onload = () => {
    activeRecord.loaded = img.naturalWidth > 0 && img.naturalHeight > 0;
    const cbs = Array.from(activeRecord.listeners);
    activeRecord.listeners.clear();
    for (const cb of cbs) {
      cb();
    }
  };
  img.onerror = () => {
    activeRecord.failed = true;
    activeRecord.listeners.clear();
  };
  img.src = entry.url;

  if (img.complete && img.naturalWidth > 0 && img.naturalHeight > 0) {
    activeRecord.loaded = true;
    activeRecord.listeners.clear();
    return {
      image: img,
      naturalWidth: img.naturalWidth,
      naturalHeight: img.naturalHeight,
    };
  }
  return null;
}
