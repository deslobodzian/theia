#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "core/frame.hpp"

namespace vision {

// Minimum even video dimension accepted by H.264 encoders (pixels).
inline constexpr uint32_t kMinVideoTrackDimensionPx = 2u;

// Computes proportional even output dimensions <= max_dimension_px (if > 0).
inline bool ComputeScaledEvenDimensions(uint32_t src_w, uint32_t src_h,
                                        int max_dimension_px, uint32_t* out_w,
                                        uint32_t* out_h) noexcept {
  if (!out_w || !out_h || src_w < kMinVideoTrackDimensionPx ||
      src_h < kMinVideoTrackDimensionPx) {
    return false;
  }
  uint32_t w = src_w;
  uint32_t h = src_h;
  const uint32_t max_dim =
      max_dimension_px > 0 ? static_cast<uint32_t>(max_dimension_px) : 0u;
  if (max_dim >= kMinVideoTrackDimensionPx && (w > max_dim || h > max_dim)) {
    const double scale =
        static_cast<double>(max_dim) / static_cast<double>(std::max(w, h));
    w = static_cast<uint32_t>(static_cast<double>(w) * scale);
    h = static_cast<uint32_t>(static_cast<double>(h) * scale);
  }
  // H.264 YUV 4:2:0 requires even width and height.
  w &= ~1u;
  h &= ~1u;
  w = std::max(w, kMinVideoTrackDimensionPx);
  h = std::max(h, kMinVideoTrackDimensionPx);
  *out_w = w;
  *out_h = h;
  return true;
}

// Per-camera video track writer interface (hardware H.264 fragmented MP4 on
// Apple Silicon macOS; lightweight portable binary fallback on Linux CI).
class VideoTrackWriter {
 public:
  virtual ~VideoTrackWriter() = default;

  virtual bool Open(const std::filesystem::path& path, uint32_t width,
                    uint32_t height, double target_fps, int bitrate_kbps,
                    double fragment_interval_s,
                    std::string* error = nullptr) = 0;

  virtual bool WriteFrame(const Frame& frame, double pts_s,
                          std::string* error = nullptr) = 0;

  virtual bool Finalize(std::string* error = nullptr) = 0;

  virtual uint32_t output_width() const noexcept = 0;
  virtual uint32_t output_height() const noexcept = 0;
  virtual uint64_t bytes_written() const noexcept = 0;
  virtual uint64_t frames_written() const noexcept = 0;
  virtual std::string codec_name() const = 0;
  virtual std::string mime_type() const = 0;
  virtual std::string file_extension() const = 0;
  virtual bool playable_in_browser() const noexcept = 0;
};

// Creates the platform-default VideoTrackWriter (AVAssetWriter H.264 fMP4 on
// macOS, portable raw fallback on non-macOS).
std::unique_ptr<VideoTrackWriter> CreateDefaultVideoTrackWriter();

// Returns true when hardware-accelerated browser-playable video encoding is
// available on the current platform.
bool IsHardwareVideoEncoderAvailable() noexcept;

std::string DefaultVideoEncoderBackendName();
std::string DefaultVideoFileExtension();

}  // namespace vision
