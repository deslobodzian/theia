#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "core/time.hpp"

namespace vision {

// Symmetric manual latency calibration bound (covers <= 0.5 s transport skew).
inline constexpr double kMaxLatencyOffsetMs = 500.0;
// Upper sanity limit on rolling-shutter frame readout time (seconds).
inline constexpr double kMaxReadoutTimeS = 10.0;
// Triple-buffered newest-wins mailbox slot count (filling, ready, processing).
inline constexpr size_t kFrameMailboxSlotCount = 3;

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
    meta_.stride =
        (stride == 0) ? width * static_cast<uint32_t>(BytesPerPixel(format))
                      : stride;
    meta_.format = format;
  }

  static Frame Borrowed(const FrameMetadata& meta, const uint8_t* ptr,
                        size_t size_bytes) {
    Frame f;
    f.meta_ = meta;
    if (f.meta_.stride == 0) {
      f.meta_.stride =
          f.meta_.width * static_cast<uint32_t>(BytesPerPixel(f.meta_.format));
    }
    f.borrowed_ = ptr;
    f.borrowed_size_ = size_bytes;
    return f;
  }

  static Frame Owned(const FrameMetadata& meta, std::vector<uint8_t> pixels) {
    Frame f;
    f.meta_ = meta;
    if (f.meta_.stride == 0) {
      f.meta_.stride =
          f.meta_.width * static_cast<uint32_t>(BytesPerPixel(f.meta_.format));
    }
    f.shared_storage_ = std::make_shared<std::vector<uint8_t>>(std::move(pixels));
    return f;
  }

  Frame Clone() const {
    if (!holds_image()) {
      Frame empty;
      empty.meta_ = meta_;
      return empty;
    }
    std::vector<uint8_t> copy(data(), data() + size());
    return Owned(meta_, std::move(copy));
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
    if (shared_storage_ && shared_storage_->size() > data_offset_) {
      return shared_storage_->data() + data_offset_;
    }
    return nullptr;
  }

  size_t size() const noexcept {
    if (borrowed_ != nullptr) return borrowed_size_;
    if (shared_storage_ && shared_storage_->size() >= data_offset_) {
      return shared_storage_->size() - data_offset_;
    }
    return 0;
  }

  bool holds_image() const noexcept {
    if (meta_.width == 0 || meta_.height == 0) return false;
    const size_t min_row =
        static_cast<size_t>(meta_.width) * BytesPerPixel(meta_.format);
    if (meta_.stride < min_row) return false;
    const size_t required =
        static_cast<size_t>(meta_.stride) * (meta_.height - 1) + min_row;
    return data() != nullptr && size() >= required;
  }

  // Converts any supported PixelFormat into tightly-packed 8-bit grayscale.
  // If already tightly-packed kGray8, returns `data()` without copying.
  const uint8_t* AsGray8(std::vector<uint8_t>& scratch) const {
    if (!holds_image()) return nullptr;
    if (meta_.format == PixelFormat::kGray8 && meta_.stride == meta_.width) {
      return data();
    }
    const uint32_t w = meta_.width;
    const uint32_t h = meta_.height;
    scratch.resize(static_cast<size_t>(w) * h);
    const uint8_t* src = data();
    for (uint32_t y = 0; y < h; ++y) {
      const uint8_t* row = src + static_cast<size_t>(y) * meta_.stride;
      uint8_t* dst = scratch.data() + static_cast<size_t>(y) * w;
      switch (meta_.format) {
        case PixelFormat::kGray8:
          std::memcpy(dst, row, w);
          break;
        case PixelFormat::kYuyv:
          for (uint32_t x = 0; x < w; ++x) dst[x] = row[x * 2];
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
    return scratch.data();
  }

 private:
  FrameMetadata meta_{};
  std::shared_ptr<std::vector<uint8_t>> shared_storage_;
  size_t data_offset_{0};
  const uint8_t* borrowed_{nullptr};
  size_t borrowed_size_{0};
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
class FrameMailbox {
 public:
  FrameMailbox() {
    for (auto& slot : slots_) {
      slot.storage = std::make_shared<std::vector<uint8_t>>();
      slot.frame = Frame(0, 0, 0, 0, 0, 0, 0, PixelFormat::kGray8, slot.storage);
    }
  }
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
    const size_t bytes = frame.size();
    const size_t target_cap =
        std::max(bytes, reserved_bytes_.load(std::memory_order_relaxed));
    if (slot.storage.use_count() > 2) {
      slot.storage = std::make_shared<std::vector<uint8_t>>();
      if (target_cap > 0) slot.storage->reserve(target_cap);
      slot.frame = Frame(0, 0, 0, 0, 0, 0, 0, PixelFormat::kGray8, slot.storage);
    } else {
      std::atomic_thread_fence(std::memory_order_acquire);
      if (target_cap > slot.storage->capacity()) {
        slot.storage->reserve(target_cap);
      }
    }
    slot.storage->resize(bytes);
    std::memcpy(slot.storage->data(), frame.data(), bytes);
    slot.frame.set_metadata(frame.metadata());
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
  struct Slot {
    std::shared_ptr<std::vector<uint8_t>> storage;
    Frame frame;
  };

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
  if (stride == 0) stride = width;
  const uint32_t row_padded =
      (width + (kBmpRowAlignBytes - 1u)) & ~(kBmpRowAlignBytes - 1u);
  const uint32_t pixel_offset = kBmpMinHeaderBytes + kBmpGrayPaletteBytes;
  const uint32_t pixel_bytes = row_padded * height;
  const uint32_t file_size = pixel_offset + pixel_bytes;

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
