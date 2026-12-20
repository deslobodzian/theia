#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "core/time.hpp"

namespace vision {

// Symmetric manual latency calibration bound (covers <= 0.5 s transport skew).
inline constexpr double kMaxLatencyOffsetMs = 500.0;
// Upper sanity limit on rolling-shutter frame readout time (seconds).
inline constexpr double kMaxReadoutTimeS = 10.0;
// Triple-buffered newest-wins mailbox slot count (filling, ready, processing).
inline constexpr size_t kFrameMailboxSlotCount = 3;
// Minimum VM page alignment for zero-copy Metal GPU input buffers (16 KiB on
// Apple Silicon). Runtime allocations align to max(this, OS page size).
inline constexpr size_t kFramePageAlignmentBytes = 16384u;
// Maximum image width/height accepted by BMP export and frame stride helpers
// (matches camera resolution sanity limit of 16384 px per axis).
inline constexpr uint32_t kMaxFrameDimensionPx = 16384u;
// Maximum recycled buffers retained in a FrameMailbox pool (triple-buffered
// slots + headroom for concurrent recorder/WS/latest_update holders).
inline constexpr size_t kFrameMailboxPoolExtraSlots = 3u;
inline constexpr size_t kFrameMailboxMaxPooledBuffers =
    kFrameMailboxSlotCount + kFrameMailboxPoolExtraSlots;
// Packed YUV 4:2:2 (YUYV / UYVY) bytes per pixel and NEON SIMD lane width.
inline constexpr uint32_t kYuv422BytesPerPixel = 2u;
inline constexpr uint32_t kNeonYuv422PixelsPerIter = 16u;

inline size_t FramePageAlignmentBytes() noexcept {
#if defined(_WIN32)
  return kFramePageAlignmentBytes;
#else
  static const size_t kAlignment = []() noexcept -> size_t {
    const long page = ::sysconf(_SC_PAGESIZE);
    const size_t os_page =
        (page > 0) ? static_cast<size_t>(page) : kFramePageAlignmentBytes;
    return std::max(os_page, kFramePageAlignmentBytes);
  }();
  return kAlignment;
#endif
}

inline size_t RoundUpToFramePageAlignment(size_t bytes) noexcept {
  if (bytes == 0u) return 0u;
  const size_t align = FramePageAlignmentBytes();
  if (bytes > std::numeric_limits<size_t>::max() - (align - 1u)) {
    return 0u;
  }
  return ((bytes + align - 1u) / align) * align;
}

// Extracts tightly-packed 8-bit grayscale luma from packed YUV 4:2:2 rows.
//   - y_first == true:  YUYV (Y0 U0 Y1 V0 ...) -> extracts even bytes.
//   - y_first == false: UYVY / 2vuy (U0 Y0 V0 Y1 ...) -> extracts odd bytes.
// Uses ARM NEON vld2q_u8 deinterleaving (16 px/iter) with exact scalar tail.
inline void ExtractPackedYuv422LumaToGray8(const uint8_t* src, uint32_t width,
                                           uint32_t height, uint32_t src_stride,
                                           bool y_first,
                                           uint8_t* dst) noexcept {
  if (!src || !dst || width == 0u || height == 0u) return;
  const uint64_t min_stride_u64 =
      static_cast<uint64_t>(width) * kYuv422BytesPerPixel;
  if (min_stride_u64 > std::numeric_limits<uint32_t>::max()) return;
  const uint32_t min_stride = static_cast<uint32_t>(min_stride_u64);
  const uint32_t eff_stride = (src_stride == 0u) ? min_stride : src_stride;
  if (eff_stride < min_stride) return;

  const size_t y_offset = y_first ? 0u : 1u;
  for (uint32_t y = 0u; y < height; ++y) {
    const uint8_t* row = src + static_cast<size_t>(y) * eff_stride;
    uint8_t* out_row = dst + static_cast<size_t>(y) * width;
    uint32_t x = 0u;
#if defined(__ARM_NEON)
    if (y_first) {
      for (; x + kNeonYuv422PixelsPerIter <= width;
           x += kNeonYuv422PixelsPerIter) {
        const uint8x16x2_t pair =
            vld2q_u8(row + static_cast<size_t>(x) * kYuv422BytesPerPixel);
        vst1q_u8(out_row + x, pair.val[0]);
      }
    } else {
      for (; x + kNeonYuv422PixelsPerIter <= width;
           x += kNeonYuv422PixelsPerIter) {
        const uint8x16x2_t pair =
            vld2q_u8(row + static_cast<size_t>(x) * kYuv422BytesPerPixel);
        vst1q_u8(out_row + x, pair.val[1]);
      }
    }
#endif
    for (; x < width; ++x) {
      out_row[x] =
          row[static_cast<size_t>(x) * kYuv422BytesPerPixel + y_offset];
    }
  }
}

// Page-aligned, page-rounded contiguous byte buffer enabling zero-copy Metal
// GPU buffer wrapping (`newBufferWithBytesNoCopy`) on Apple Silicon unified
// memory even for non-page-multiple frame sizes (e.g. 1280x720 = 921,600 B).
class AlignedByteBuffer {
 public:
  AlignedByteBuffer() = default;
  ~AlignedByteBuffer() { Release(); }

  AlignedByteBuffer(const AlignedByteBuffer&) = delete;
  AlignedByteBuffer& operator=(const AlignedByteBuffer&) = delete;

  AlignedByteBuffer(AlignedByteBuffer&& other) noexcept
      : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.size_ = 0u;
    other.capacity_ = 0u;
  }

  AlignedByteBuffer& operator=(AlignedByteBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      data_ = other.data_;
      size_ = other.size_;
      capacity_ = other.capacity_;
      other.data_ = nullptr;
      other.size_ = 0u;
      other.capacity_ = 0u;
    }
    return *this;
  }

  void Reserve(size_t min_bytes) {
    if (min_bytes <= capacity_) return;
    const size_t align = FramePageAlignmentBytes();
    const size_t alloc_bytes = RoundUpToFramePageAlignment(min_bytes);
    if (alloc_bytes == 0u) {
      throw std::bad_alloc();
    }
    uint8_t* next = nullptr;
#if !defined(_WIN32)
    void* raw = nullptr;
    if (::posix_memalign(&raw, align, alloc_bytes) != 0 || raw == nullptr) {
      throw std::bad_alloc();
    }
    next = static_cast<uint8_t*>(raw);
#else
    next = static_cast<uint8_t*>(
        ::operator new(alloc_bytes, std::align_val_t{align}));
#endif
    const size_t preserved_size = size_;
    if (preserved_size > 0u && data_ != nullptr) {
      std::memcpy(next, data_, preserved_size);
    }
    // Zero-initialize trailing bytes in the newly allocated pages so Metal
    // zero-copy buffers never expose uninitialized memory past logical size_.
    if (alloc_bytes > preserved_size) {
      std::memset(next + preserved_size, 0, alloc_bytes - preserved_size);
    }
    Release();
    data_ = next;
    size_ = preserved_size;
    capacity_ = alloc_bytes;
  }

  void Resize(size_t bytes) {
    if (bytes > capacity_) {
      Reserve(bytes);
    }
    size_ = bytes;
  }

  void clear() noexcept { size_ = 0u; }

  uint8_t* data() noexcept { return data_; }
  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return capacity_; }
  bool empty() const noexcept { return size_ == 0u; }

 private:
  void Release() noexcept {
    if (!data_) return;
#if !defined(_WIN32)
    std::free(data_);
#else
    ::operator delete(data_, std::align_val_t{FramePageAlignmentBytes()});
#endif
    data_ = nullptr;
    size_ = 0u;
    capacity_ = 0u;
  }

  uint8_t* data_{nullptr};
  size_t size_{0u};
  size_t capacity_{0u};
};

// Integer BT.601 luma coefficients summing to 256 (0.299 R + 0.587 G + 0.114 B).
inline constexpr uint32_t kBt601LumaWeightR = 77u;
inline constexpr uint32_t kBt601LumaWeightG = 150u;
inline constexpr uint32_t kBt601LumaWeightB = 29u;
inline constexpr unsigned kBt601LumaShiftBits = 8u;
static_assert(kBt601LumaWeightR + kBt601LumaWeightG + kBt601LumaWeightB ==
              (1u << kBt601LumaShiftBits));

constexpr uint8_t RgbToLumaBt601(uint32_t r, uint32_t g, uint32_t b) noexcept {
  return static_cast<uint8_t>((kBt601LumaWeightR * r + kBt601LumaWeightG * g +
                               kBt601LumaWeightB * b) >>
                              kBt601LumaShiftBits);
}

// BT.601 YUV422 (Y0 U Y1 V) fixed-point Q8 RGB conversion constants and
// macropixel byte layout.
inline constexpr size_t kYuyvMacropixelBytes = 4u;
inline constexpr size_t kYuyvVByteOffset = 3u;
inline constexpr int kBt601ChromaOffset = 128;
inline constexpr int kBt601RFromVQ8 = 359;
inline constexpr int kBt601GFromUQ8 = 88;
inline constexpr int kBt601GFromVQ8 = 183;
inline constexpr int kBt601BFromUQ8 = 454;
inline constexpr int kBt601FixedShiftBits = 8;
inline constexpr int kMaxUint8Channel = 255;

// Bounds-safe packed YUYV (Y0 U Y1 V) single-pixel BT.601 RGB sampler.
// Safely handles odd-width YUYV rows where the trailing column lacks a V byte
// by borrowing chroma from the preceding macropixel (or neutral chroma if w==1).
inline void SampleYuyvPixelRgb(const uint8_t* row, size_t row_bytes,
                               uint32_t x, uint8_t* r_out, uint8_t* g_out,
                               uint8_t* b_out) noexcept {
  if (!row || !r_out || !g_out || !b_out) return;
  const size_t y_idx = static_cast<size_t>(x) * kYuv422BytesPerPixel;
  if (y_idx >= row_bytes) {
    *r_out = 0u;
    *g_out = 0u;
    *b_out = 0u;
    return;
  }
  const int y_val = static_cast<int>(row[y_idx]);
  const size_t pair_byte = static_cast<size_t>(x & ~1u) * kYuv422BytesPerPixel;
  int u_val = 0;
  int v_val = 0;
  if (pair_byte + kYuyvVByteOffset < row_bytes) {
    u_val = static_cast<int>(row[pair_byte + 1u]) - kBt601ChromaOffset;
    v_val =
        static_cast<int>(row[pair_byte + kYuyvVByteOffset]) - kBt601ChromaOffset;
  } else if (pair_byte >= kYuyvMacropixelBytes && pair_byte - 1u < row_bytes) {
    // Trailing odd pixel: reuse previous full macropixel's U/V chroma.
    u_val =
        static_cast<int>(row[pair_byte - kYuyvVByteOffset]) - kBt601ChromaOffset;
    v_val = static_cast<int>(row[pair_byte - 1u]) - kBt601ChromaOffset;
  }
  const int r = y_val + ((kBt601RFromVQ8 * v_val) >> kBt601FixedShiftBits);
  const int g =
      y_val -
      ((kBt601GFromUQ8 * u_val + kBt601GFromVQ8 * v_val) >> kBt601FixedShiftBits);
  const int b = y_val + ((kBt601BFromUQ8 * u_val) >> kBt601FixedShiftBits);
  *r_out = static_cast<uint8_t>(std::clamp(r, 0, kMaxUint8Channel));
  *g_out = static_cast<uint8_t>(std::clamp(g, 0, kMaxUint8Channel));
  *b_out = static_cast<uint8_t>(std::clamp(b, 0, kMaxUint8Channel));
}

// Windows BMP (BITMAPFILEHEADER + BITMAPINFOHEADER) wire layout constants for
// uncompressed grayscale / BGR / BGRA frame encoding and decoding.
inline constexpr uint32_t kBmpFileHeaderBytes = 14u;
inline constexpr uint32_t kBmpInfoHeaderBytes = 40u;
inline constexpr uint32_t kBmpMinHeaderBytes =
    kBmpFileHeaderBytes + kBmpInfoHeaderBytes;
inline constexpr uint32_t kBmpGrayPaletteEntries = 256u;
inline constexpr uint32_t kBmpPaletteEntryBytes = 4u;
inline constexpr uint32_t kBmpGrayPaletteBytes =
    kBmpGrayPaletteEntries * kBmpPaletteEntryBytes;
inline constexpr uint32_t kBmpRowAlignBytes = 4u;

inline constexpr size_t kBmpOffsetFileSize = 2u;
inline constexpr size_t kBmpOffsetPixelData = 10u;
inline constexpr size_t kBmpOffsetDibHeaderSize = 14u;
inline constexpr size_t kBmpOffsetWidth = 18u;
inline constexpr size_t kBmpOffsetHeight = 22u;
inline constexpr size_t kBmpOffsetPlanes = 26u;
inline constexpr size_t kBmpOffsetBitsPerPixel = 28u;
inline constexpr size_t kBmpOffsetCompression = 30u;
inline constexpr size_t kBmpOffsetImageSize = 34u;
inline constexpr size_t kBmpOffsetColorsUsed = 46u;
inline constexpr size_t kBmpOffsetPalette = kBmpMinHeaderBytes;

inline constexpr uint16_t kBmpPlanes = 1u;
inline constexpr uint16_t kBmpBitsPerPixelGray8 = 8u;
inline constexpr uint16_t kBmpBitsPerPixelBgr24 = 24u;
inline constexpr uint16_t kBmpBitsPerPixelBgra32 = 32u;
inline constexpr uint32_t kBmpCompressionRgb = 0u;  // BI_RGB (uncompressed)

static_assert(kBmpOffsetDibHeaderSize == kBmpFileHeaderBytes);
static_assert(kBmpMinHeaderBytes == 54u);
static_assert(kBmpOffsetPalette == kBmpMinHeaderBytes);
static_assert(kBmpGrayPaletteBytes == 1024u);

enum class PixelFormat : uint32_t {
  kGray8 = 0,
  kRgb8 = 1,
  kBgr8 = 2,
  kYuyv = 3,
  kBgra8 = 4,
};

constexpr size_t BytesPerPixel(PixelFormat format) noexcept {
  switch (format) {
    case PixelFormat::kGray8:
      return 1;
    case PixelFormat::kRgb8:
    case PixelFormat::kBgr8:
      return 3;
    case PixelFormat::kYuyv:
      return 2;
    case PixelFormat::kBgra8:
      return 4;
  }
  return 1;
}

constexpr std::string_view PixelFormatToString(PixelFormat format) noexcept {
  switch (format) {
    case PixelFormat::kGray8:
      return "Gray8";
    case PixelFormat::kRgb8:
      return "Rgb8";
    case PixelFormat::kBgr8:
      return "Bgr8";
    case PixelFormat::kYuyv:
      return "Yuyv";
    case PixelFormat::kBgra8:
      return "Bgra8";
  }
  return "Unknown";
}

enum class ClockDomain : uint32_t {
  kHostMonotonic = 0,
  kDeviceMonotonic = 1,
  kSystemRealtime = 2,
  kUnknown = 3,
};

constexpr std::string_view ClockDomainToString(ClockDomain domain) noexcept {
  switch (domain) {
    case ClockDomain::kHostMonotonic:
      return "host_monotonic";
    case ClockDomain::kDeviceMonotonic:
      return "device_monotonic";
    case ClockDomain::kSystemRealtime:
      return "system_realtime";
    case ClockDomain::kUnknown:
      return "unknown";
  }
  return "unknown";
}

enum class TimestampKind : uint32_t {
  kExposure = 0,
  kDelivery = 1,
  kPresentation = 2,
  kStartOfExposure = 3,
  kEndOfFrame = 4,
};

enum class TimestampMappingQuality : uint32_t {
  kExact = 0,
  kInterpolated = 1,
  kEstimated = 2,
  kUnsynchronized = 3,
};

// Maps a captured timestamp into estimated frame-center exposure midpoint,
// subtracting any calibrated latency bias. Returns std::nullopt on overflow or
// underflow.
//
// TimestampKind conventions (all in host monotonic steady_now_ns() domain):
//   - kStartOfExposure: stamp_ns is exposure start -> +exposure_ns / 2
//   - kEndOfFrame:      stamp_ns is end of last row (t_0 + readout + exposure)
//                       -> frame-center midpoint is stamp_ns - readout_ns / 2
//                       - exposure_ns / 2
//   - kExposure:        stamp_ns is already exposure midpoint -> +0
//   - kDelivery / kPresentation: post-exposure host timestamp -> +0 (minus
//                       latency_offset_ns only)
inline std::optional<uint64_t> CaptureMidpoint(
    uint64_t stamp_ns, TimestampKind kind, uint64_t exposure_ns,
    uint64_t readout_ns, uint64_t latency_offset_ns) noexcept {
  uint64_t later = 0;
  uint64_t earlier = latency_offset_ns;
  if (kind == TimestampKind::kStartOfExposure) {
    later = exposure_ns / 2;
  } else if (kind == TimestampKind::kEndOfFrame) {
    const uint64_t half_readout = readout_ns / 2;
    const uint64_t half_exp = exposure_ns / 2;
    if (half_readout > UINT64_MAX - half_exp) return std::nullopt;
    const uint64_t geometry = half_readout + half_exp;
    if (geometry > UINT64_MAX - earlier) return std::nullopt;
    earlier += geometry;
  }
  if (later >= earlier) {
    const uint64_t net_later = later - earlier;
    if (stamp_ns > UINT64_MAX - net_later) return std::nullopt;
    return stamp_ns + net_later;
  }
  const uint64_t net_earlier = earlier - later;
  if (stamp_ns < net_earlier) return std::nullopt;
  return stamp_ns - net_earlier;
}

struct FrameMetadata {
  uint32_t camera_id{0};
  uint64_t session_id{0};
  uint64_t sequence_number{0};
  int64_t capture_time_ns{0};
  int64_t raw_timestamp_ns{0};
  ClockDomain clock_domain{ClockDomain::kHostMonotonic};
  TimestampKind timestamp_kind{TimestampKind::kExposure};
  TimestampMappingQuality mapping_quality{TimestampMappingQuality::kExact};
  uint64_t exposure_ns{0};
  uint64_t readout_ns{0};
  uint32_t width{0};
  uint32_t height{0};
  uint32_t stride{0};
  PixelFormat format{PixelFormat::kGray8};

  bool operator==(const FrameMetadata&) const = default;
};

// Image frame carrying metadata + owned, shared, or borrowed pixel memory.
class Frame {
 public:
  Frame() = default;
  ~Frame() = default;

  // Computes `width * BytesPerPixel(format)` in uint32_t, returning 0 on
  // overflow so `holds_image()` fails closed instead of wrapping stride.
  static constexpr uint32_t CheckedDefaultStride(uint32_t width,
                                                 PixelFormat format) noexcept {
    const uint64_t row =
        static_cast<uint64_t>(width) * static_cast<uint64_t>(BytesPerPixel(format));
    if (row > std::numeric_limits<uint32_t>::max()) return 0u;
    return static_cast<uint32_t>(row);
  }

  Frame(uint32_t camera_id, uint64_t session_id, uint64_t sequence_number,
        int64_t capture_time_ns, uint32_t width, uint32_t height,
        uint32_t stride, PixelFormat format,
        std::shared_ptr<std::vector<uint8_t>> storage, size_t offset = 0)
      : shared_storage_(std::move(storage)), data_offset_(offset) {
    meta_.camera_id = camera_id;
    meta_.session_id = session_id;
    meta_.sequence_number = sequence_number;
    meta_.capture_time_ns = capture_time_ns;
    meta_.raw_timestamp_ns = capture_time_ns;
    meta_.width = width;
    meta_.height = height;
    meta_.stride = (stride == 0) ? CheckedDefaultStride(width, format) : stride;
    meta_.format = format;
  }

  Frame(uint32_t camera_id, uint64_t session_id, uint64_t sequence_number,
        int64_t capture_time_ns, uint32_t width, uint32_t height,
        uint32_t stride, PixelFormat format,
        std::shared_ptr<AlignedByteBuffer> storage, size_t offset = 0)
      : aligned_storage_(std::move(storage)), data_offset_(offset) {
    meta_.camera_id = camera_id;
    meta_.session_id = session_id;
    meta_.sequence_number = sequence_number;
    meta_.capture_time_ns = capture_time_ns;
    meta_.raw_timestamp_ns = capture_time_ns;
    meta_.width = width;
    meta_.height = height;
    meta_.stride = (stride == 0) ? CheckedDefaultStride(width, format) : stride;
    meta_.format = format;
  }

  static Frame Borrowed(const FrameMetadata& meta, const uint8_t* ptr,
                        size_t size_bytes, size_t backing_bytes = 0u) {
    Frame f;
    f.meta_ = meta;
    if (f.meta_.stride == 0) {
      f.meta_.stride = CheckedDefaultStride(f.meta_.width, f.meta_.format);
    }
    f.borrowed_ = ptr;
    f.borrowed_size_ = size_bytes;
    f.borrowed_backing_bytes_ = backing_bytes;
    return f;
  }

  static Frame Owned(const FrameMetadata& meta, std::vector<uint8_t> pixels) {
    Frame f;
    f.meta_ = meta;
    if (f.meta_.stride == 0) {
      f.meta_.stride = CheckedDefaultStride(f.meta_.width, f.meta_.format);
    }
    f.shared_storage_ = std::make_shared<std::vector<uint8_t>>(std::move(pixels));
    return f;
  }

  static Frame OwnedAligned(const FrameMetadata& meta,
                            std::shared_ptr<AlignedByteBuffer> storage,
                            size_t offset = 0u) {
    Frame f;
    f.meta_ = meta;
    if (f.meta_.stride == 0) {
      f.meta_.stride = CheckedDefaultStride(f.meta_.width, f.meta_.format);
    }
    f.aligned_storage_ = std::move(storage);
    f.data_offset_ = offset;
    return f;
  }

  Frame Clone() const {
    if (!holds_image()) {
      Frame empty;
      empty.meta_ = meta_;
      return empty;
    }
    auto copy = std::make_shared<AlignedByteBuffer>();
    const size_t n = size();
    copy->Resize(n);
    std::memcpy(copy->data(), data(), n);
    return OwnedAligned(meta_, std::move(copy));
  }

  const FrameMetadata& metadata() const noexcept { return meta_; }
  FrameMetadata& mutable_metadata() noexcept { return meta_; }
  void set_metadata(const FrameMetadata& m) noexcept { meta_ = m; }

  uint32_t camera_id() const noexcept { return meta_.camera_id; }
  uint64_t session_id() const noexcept { return meta_.session_id; }
  uint64_t sequence_number() const noexcept { return meta_.sequence_number; }
  int64_t capture_time_ns() const noexcept { return meta_.capture_time_ns; }
  TimestampKind timestamp_kind() const noexcept { return meta_.timestamp_kind; }
  uint64_t exposure_ns() const noexcept { return meta_.exposure_ns; }
  uint64_t readout_ns() const noexcept { return meta_.readout_ns; }
  uint32_t width() const noexcept { return meta_.width; }
  uint32_t height() const noexcept { return meta_.height; }
  uint32_t stride() const noexcept { return meta_.stride; }
  PixelFormat format() const noexcept { return meta_.format; }

  bool is_borrowed() const noexcept { return borrowed_ != nullptr; }

  const uint8_t* data() const noexcept {
    if (borrowed_ != nullptr) return borrowed_;
    if (aligned_storage_ && aligned_storage_->size() > data_offset_) {
      return aligned_storage_->data() + data_offset_;
    }
    if (shared_storage_ && shared_storage_->size() > data_offset_) {
      return shared_storage_->data() + data_offset_;
    }
    return nullptr;
  }

  size_t size() const noexcept {
    if (borrowed_ != nullptr) return borrowed_size_;
    if (aligned_storage_ && aligned_storage_->size() >= data_offset_) {
      return aligned_storage_->size() - data_offset_;
    }
    if (shared_storage_ && shared_storage_->size() >= data_offset_) {
      return shared_storage_->size() - data_offset_;
    }
    return 0;
  }

  // Returns the page-rounded backing allocation capacity in bytes when backed
  // by page-aligned storage (or explicitly supplied on Borrowed()), or 0 for
  // unaligned std::vector storage.
  size_t backing_bytes() const noexcept {
    if (borrowed_ != nullptr) return borrowed_backing_bytes_;
    if (aligned_storage_ && aligned_storage_->capacity() >= data_offset_) {
      return aligned_storage_->capacity() - data_offset_;
    }
    return 0u;
  }

  bool holds_image() const noexcept {
    if (meta_.width == 0 || meta_.height == 0) return false;
    const size_t bpp = BytesPerPixel(meta_.format);
    if (static_cast<size_t>(meta_.width) >
        std::numeric_limits<size_t>::max() / bpp) {
      return false;
    }
    const size_t min_row = static_cast<size_t>(meta_.width) * bpp;
    if (meta_.stride < min_row) return false;
    const size_t stride_sz = static_cast<size_t>(meta_.stride);
    const size_t prior_rows = static_cast<size_t>(meta_.height - 1u);
    if (prior_rows > 0u &&
        stride_sz > (std::numeric_limits<size_t>::max() - min_row) / prior_rows) {
      return false;
    }
    const size_t required = stride_sz * prior_rows + min_row;
    return data() != nullptr && size() >= required;
  }

  // Converts any supported PixelFormat into tightly-packed 8-bit grayscale.
  // If already tightly-packed kGray8, returns `data()` without copying.
  const uint8_t* AsGray8(std::vector<uint8_t>& scratch) const {
    if (!holds_image()) return nullptr;
    if (meta_.format == PixelFormat::kGray8 && meta_.stride == meta_.width) {
      return data();
    }
    scratch.resize(static_cast<size_t>(meta_.width) * meta_.height);
    ConvertToGray8(scratch.data());
    return scratch.data();
  }

  // Overload writing converted grayscale into page-aligned AlignedByteBuffer
  // scratch so non-Gray8 frames also take the zero-copy Metal GPU path.
  const uint8_t* AsGray8(AlignedByteBuffer& scratch) const {
    if (!holds_image()) return nullptr;
    if (meta_.format == PixelFormat::kGray8 && meta_.stride == meta_.width) {
      return data();
    }
    scratch.Resize(static_cast<size_t>(meta_.width) * meta_.height);
    ConvertToGray8(scratch.data());
    return scratch.data();
  }

 private:
  void ConvertToGray8(uint8_t* dst_buf) const noexcept {
    const uint32_t w = meta_.width;
    const uint32_t h = meta_.height;
    const uint8_t* src = data();
    if (meta_.format == PixelFormat::kYuyv) {
      ExtractPackedYuv422LumaToGray8(src, w, h, meta_.stride, /*y_first=*/true,
                                     dst_buf);
      return;
    }
    for (uint32_t y = 0; y < h; ++y) {
      const uint8_t* row = src + static_cast<size_t>(y) * meta_.stride;
      uint8_t* dst = dst_buf + static_cast<size_t>(y) * w;
      switch (meta_.format) {
        case PixelFormat::kGray8:
          std::memcpy(dst, row, w);
          break;
        case PixelFormat::kYuyv:
          break;
        case PixelFormat::kRgb8:
          for (uint32_t x = 0; x < w; ++x) {
            const uint32_t r = row[x * 3 + 0];
            const uint32_t g = row[x * 3 + 1];
            const uint32_t b = row[x * 3 + 2];
            dst[x] = RgbToLumaBt601(r, g, b);
          }
          break;
        case PixelFormat::kBgr8:
          for (uint32_t x = 0; x < w; ++x) {
            const uint32_t b = row[x * 3 + 0];
            const uint32_t g = row[x * 3 + 1];
            const uint32_t r = row[x * 3 + 2];
            dst[x] = RgbToLumaBt601(r, g, b);
          }
          break;
        case PixelFormat::kBgra8:
          for (uint32_t x = 0; x < w; ++x) {
            const uint32_t b = row[x * 4 + 0];
            const uint32_t g = row[x * 4 + 1];
            const uint32_t r = row[x * 4 + 2];
            dst[x] = RgbToLumaBt601(r, g, b);
          }
          break;
      }
    }
  }

  FrameMetadata meta_{};
  std::shared_ptr<std::vector<uint8_t>> shared_storage_;
  std::shared_ptr<AlignedByteBuffer> aligned_storage_;
  size_t data_offset_{0};
  const uint8_t* borrowed_{nullptr};
  size_t borrowed_size_{0};
  size_t borrowed_backing_bytes_{0};
};

// Computes the effective exposure-midpoint capture timestamp (in host monotonic
// steady_now_ns() domain) for `frame`, using `frame.readout_ns()` when > 0,
// otherwise `readout_time_s`, and applying `latency_offset_ms` (clamped to
// [-500, 500] ms) via a single CaptureMidpoint() call.
inline int64_t ComputeEffectiveCaptureNs(
    const Frame& frame, double readout_time_s = 0.0,
    double latency_offset_ms = 0.0,
    bool correct_capture_midpoint = true) noexcept {
  int64_t effective_capture_ns = frame.capture_time_ns();
  if (!correct_capture_midpoint || effective_capture_ns <= 0) {
    return effective_capture_ns;
  }
  const uint64_t raw_ns = static_cast<uint64_t>(effective_capture_ns);
  const uint64_t eff_readout_ns =
      (frame.readout_ns() > 0)
          ? frame.readout_ns()
          : (std::isfinite(readout_time_s) && readout_time_s > 0.0 &&
                     readout_time_s < kMaxReadoutTimeS
                 ? static_cast<uint64_t>(
                       std::llround(readout_time_s * static_cast<double>(kNsPerS)))
                 : 0ULL);
  const double lat_ms =
      std::isfinite(latency_offset_ms)
          ? std::clamp(latency_offset_ms, -kMaxLatencyOffsetMs,
                       kMaxLatencyOffsetMs)
          : 0.0;
  const uint64_t max_i64 =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (lat_ms >= 0.0) {
    const uint64_t lat_ns =
        static_cast<uint64_t>(std::llround(lat_ms * static_cast<double>(kNsPerMs)));
    if (const auto mid = CaptureMidpoint(
            raw_ns, frame.timestamp_kind(), frame.exposure_ns(),
            eff_readout_ns, lat_ns);
        mid.has_value() && *mid <= max_i64) {
      effective_capture_ns = static_cast<int64_t>(*mid);
    }
  } else {
    const uint64_t advance_ns = static_cast<uint64_t>(
        std::llround(-lat_ms * static_cast<double>(kNsPerMs)));
    if (const auto mid = CaptureMidpoint(
            raw_ns, frame.timestamp_kind(), frame.exposure_ns(),
            eff_readout_ns, 0ULL);
        mid.has_value() && *mid <= max_i64 - advance_ns) {
      effective_capture_ns = static_cast<int64_t>(*mid + advance_ns);
    }
  }
  return effective_capture_ns;
}

// Triple-buffered newest-wins handoff between capture and detector threads.
// Uses a thread-safe page-aligned AlignedByteBuffer recycle pool with
// std::shared_ptr custom deleters so published frames wrap zero-copy on Apple
// Silicon Metal without staging memcpy AND recycle with strict C++23
// happens-before synchronization (never relying on shared_ptr::use_count()).
class FrameMailbox {
 public:
  FrameMailbox() : pool_(std::make_shared<BufferPool>()) {}
  FrameMailbox(const FrameMailbox&) = delete;
  FrameMailbox& operator=(const FrameMailbox&) = delete;

  void Reserve(size_t bytes) {
    // Only record the target reservation size; never mutate active slot
    // storage here because slots may be concurrently read by the consumer or
    // external Frame copies, or being written by Publish().
    reserved_bytes_.store(bytes, std::memory_order_relaxed);
  }

  bool Publish(const Frame& frame) {
    if (!frame.holds_image() || frame.data() == nullptr) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    // Serialize concurrent producers (e.g. live camera callbacks + external
    // PublishFrame()) so filling_ and slots_[filling_] have a single writer.
    std::lock_guard pub_lock(publish_mu_);
    Slot& slot = slots_[filling_];
    // Release filling_'s previous Frame first: if no external consumer still
    // holds a copy of its shared_ptr, the custom deleter immediately recycles
    // the exact page-aligned buffer into pool_ with full shared_ptr acq_rel
    // synchronization (zero allocations in steady state, zero TSan races).
    slot.frame = Frame();

    const size_t bytes = frame.size();
    const size_t target_cap =
        std::max(bytes, reserved_bytes_.load(std::memory_order_relaxed));
    auto raw_buf = pool_->Acquire(target_cap);
    raw_buf->Resize(bytes);
    std::memcpy(raw_buf->data(), frame.data(), bytes);

    std::shared_ptr<BufferPool> pool_ref = pool_;
    std::shared_ptr<AlignedByteBuffer> shared_buf(
        raw_buf.release(),
        [pool_ref = std::move(pool_ref)](AlignedByteBuffer* ptr) noexcept {
          pool_ref->Release(ptr);
        });
    slot.frame = Frame::OwnedAligned(frame.metadata(), std::move(shared_buf));
    {
      std::lock_guard lock(mutex_);
      std::swap(filling_, ready_);
      if (ready_fresh_) dropped_.fetch_add(1, std::memory_order_relaxed);
      ready_fresh_ = true;
    }
    return true;
  }

  const Frame* TakeNewest() {
    std::lock_guard lock(mutex_);
    if (!ready_fresh_) return nullptr;
    std::swap(processing_, ready_);
    ready_fresh_ = false;
    return &slots_[processing_].frame;
  }

  bool HasReady() const {
    std::lock_guard lock(mutex_);
    return ready_fresh_;
  }

  void DiscardReady() {
    std::lock_guard lock(mutex_);
    if (!ready_fresh_) return;
    ready_fresh_ = false;
    dropped_.fetch_add(1, std::memory_order_relaxed);
  }

  void CountDropped(uint64_t frames) {
    dropped_.fetch_add(frames, std::memory_order_relaxed);
  }

  uint64_t dropped() const noexcept {
    return dropped_.load(std::memory_order_relaxed);
  }

 private:
  struct BufferPool {
    std::mutex mu;
    std::vector<std::unique_ptr<AlignedByteBuffer>> free_list;

    std::unique_ptr<AlignedByteBuffer> Acquire(size_t target_cap) {
      std::unique_ptr<AlignedByteBuffer> buf;
      {
        std::lock_guard lk(mu);
        if (!free_list.empty()) {
          buf = std::move(free_list.back());
          free_list.pop_back();
        }
      }
      if (!buf) {
        buf = std::make_unique<AlignedByteBuffer>();
      }
      if (target_cap > buf->capacity()) {
        buf->Reserve(target_cap);
      }
      return buf;
    }

    void Release(AlignedByteBuffer* ptr) noexcept {
      if (!ptr) return;
      std::unique_ptr<AlignedByteBuffer> owned(ptr);
      owned->clear();
      std::lock_guard lk(mu);
      if (free_list.size() < kFrameMailboxMaxPooledBuffers) {
        free_list.push_back(std::move(owned));
      }
    }
  };

  struct Slot {
    Frame frame;
  };

  std::shared_ptr<BufferPool> pool_;
  std::array<Slot, kFrameMailboxSlotCount> slots_;
  std::mutex publish_mu_;
  mutable std::mutex mutex_;
  size_t filling_{0};
  size_t ready_{1};
  size_t processing_{2};
  std::atomic<size_t> reserved_bytes_{0};
  bool ready_fresh_{false};
  std::atomic<uint64_t> dropped_{0};
};

// Zero-dependency 8-bit grayscale BMP encoder for fast browser/recording export.
inline std::vector<uint8_t> EncodeGray8Bmp(const uint8_t* gray, uint32_t width,
                                           uint32_t height,
                                           uint32_t stride = 0) {
  if (!gray || width == 0 || height == 0) return {};
  if (width > kMaxFrameDimensionPx || height > kMaxFrameDimensionPx) return {};
  if (stride == 0) {
    stride = width;
  } else if (stride < width) {
    return {};
  }
  const uint64_t row_padded_u64 =
      (static_cast<uint64_t>(width) + (kBmpRowAlignBytes - 1u)) &
      ~static_cast<uint64_t>(kBmpRowAlignBytes - 1u);
  const uint64_t pixel_offset_u64 =
      static_cast<uint64_t>(kBmpMinHeaderBytes) + kBmpGrayPaletteBytes;
  const uint64_t pixel_bytes_u64 =
      row_padded_u64 * static_cast<uint64_t>(height);
  const uint64_t file_size_u64 = pixel_offset_u64 + pixel_bytes_u64;
  if (file_size_u64 > std::numeric_limits<uint32_t>::max() ||
      height > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return {};
  }
  const uint32_t row_padded = static_cast<uint32_t>(row_padded_u64);
  const uint32_t pixel_offset = static_cast<uint32_t>(pixel_offset_u64);
  const uint32_t pixel_bytes = static_cast<uint32_t>(pixel_bytes_u64);
  const uint32_t file_size = static_cast<uint32_t>(file_size_u64);

  std::vector<uint8_t> out(file_size, 0);
  auto put16 = [&](size_t off, uint16_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  };
  auto put32 = [&](size_t off, uint32_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };

  // BITMAPFILEHEADER
  out[0] = 'B';
  out[1] = 'M';
  put32(kBmpOffsetFileSize, file_size);
  put32(kBmpOffsetPixelData, pixel_offset);

  // BITMAPINFOHEADER (negative height = top-down)
  put32(kBmpOffsetDibHeaderSize, kBmpInfoHeaderBytes);
  put32(kBmpOffsetWidth, width);
  put32(kBmpOffsetHeight, static_cast<uint32_t>(-static_cast<int32_t>(height)));
  put16(kBmpOffsetPlanes, kBmpPlanes);
  put16(kBmpOffsetBitsPerPixel, kBmpBitsPerPixelGray8);
  put32(kBmpOffsetCompression, kBmpCompressionRgb);
  put32(kBmpOffsetImageSize, pixel_bytes);
  put32(kBmpOffsetColorsUsed, kBmpGrayPaletteEntries);

  // Grayscale palette
  for (uint32_t i = 0; i < kBmpGrayPaletteEntries; ++i) {
    const size_t p = kBmpOffsetPalette + i * kBmpPaletteEntryBytes;
    out[p + 0] = static_cast<uint8_t>(i);
    out[p + 1] = static_cast<uint8_t>(i);
    out[p + 2] = static_cast<uint8_t>(i);
    out[p + 3] = 0u;
  }

  for (uint32_t y = 0; y < height; ++y) {
    std::memcpy(out.data() + pixel_offset + static_cast<size_t>(y) * row_padded,
                gray + static_cast<size_t>(y) * stride, width);
  }
  return out;
}

}  // namespace vision
