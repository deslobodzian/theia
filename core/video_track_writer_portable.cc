#include "core/video_track_writer.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace vision {
namespace {

// Portable raw match track header magic ("THV1") and record framing constants.
constexpr char kPortableTrackMagic[4] = {'T', 'H', 'V', '1'};
constexpr uint32_t kPortableHeaderBytes = 20u;
constexpr uint32_t kPortableFrameHeaderBytes = 20u;
constexpr double kPortableFpsHundredthsScale = 100.0;
constexpr double kUsPerSecond = 1'000'000.0;
constexpr double kMinTargetFps = 1.0;
constexpr double kMaxTargetFps = 240.0;

void WriteLe32(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void WriteLe64(uint8_t* dst, uint64_t v) noexcept {
  for (size_t i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
  }
}

class PortableVideoTrackWriter final : public VideoTrackWriter {
 public:
  PortableVideoTrackWriter() = default;

  ~PortableVideoTrackWriter() override {
    if (file_ != nullptr) {
      std::string ignored;
      (void)Finalize(&ignored);
    }
  }

  bool Open(const std::filesystem::path& path, uint32_t width, uint32_t height,
            double target_fps, int bitrate_kbps, double fragment_interval_s,
            std::string* error) override {
    if (file_ != nullptr) {
      if (error) *error = "video track writer is already open";
      return false;
    }
    if (path.empty()) {
      if (error) *error = "video track output path is empty";
      return false;
    }
    uint32_t even_w = 0;
    uint32_t even_h = 0;
    if (!ComputeScaledEvenDimensions(width, height, 0, &even_w, &even_h)) {
      if (error) *error = "invalid video dimensions";
      return false;
    }
    if (!std::isfinite(target_fps) || target_fps < kMinTargetFps ||
        target_fps > kMaxTargetFps) {
      if (error) *error = "invalid target_fps";
      return false;
    }
    if (bitrate_kbps <= 0 || !std::isfinite(fragment_interval_s) ||
        fragment_interval_s <= 0.0) {
      if (error) *error = "invalid bitrate_kbps or fragment_interval_s";
      return false;
    }

    std::error_code ec;
    if (path.has_parent_path()) {
      std::filesystem::create_directories(path.parent_path(), ec);
      if (ec) {
        if (error) {
          *error = "failed to create parent directory: " + ec.message();
        }
        return false;
      }
    }

    file_ = std::fopen(path.string().c_str(), "wb");
    if (!file_) {
      if (error) *error = "failed to open portable video track: " + path.string();
      return false;
    }

    uint8_t header[kPortableHeaderBytes]{};
    std::memcpy(header, kPortableTrackMagic, sizeof(kPortableTrackMagic));
    WriteLe32(header + 4, even_w);
    WriteLe32(header + 8, even_h);
    WriteLe32(header + 12,
              static_cast<uint32_t>(
                  std::llround(target_fps * kPortableFpsHundredthsScale)));
    WriteLe32(header + 16, static_cast<uint32_t>(bitrate_kbps));
    if (std::fwrite(header, 1, sizeof(header), file_) != sizeof(header)) {
      std::fclose(file_);
      file_ = nullptr;
      if (error) *error = "failed to write portable video header";
      return false;
    }
    std::fflush(file_);

    output_width_ = even_w;
    output_height_ = even_h;
    frames_written_.store(0, std::memory_order_relaxed);
    bytes_written_.store(sizeof(header), std::memory_order_relaxed);
    return true;
  }

  bool WriteFrame(const Frame& frame, double pts_s,
                  std::string* error) override {
    if (!file_) {
      if (error) *error = "portable video track writer is not open";
      return false;
    }
    if (!frame.holds_image() || frame.data() == nullptr) {
      if (error) *error = "frame has no valid image payload";
      return false;
    }
    const uint64_t pts_us =
        (std::isfinite(pts_s) && pts_s > 0.0)
            ? static_cast<uint64_t>(std::llround(pts_s * kUsPerSecond))
            : 0ULL;
    // Store compact frame metadata + up to one row sample so CI tests stay tiny.
    const uint32_t payload_bytes =
        static_cast<uint32_t>(std::min<size_t>(frame.size(), frame.stride()));
    uint8_t rec_hdr[kPortableFrameHeaderBytes]{};
    WriteLe64(rec_hdr + 0, pts_us);
    WriteLe32(rec_hdr + 8, frame.width());
    WriteLe32(rec_hdr + 12, frame.height());
    WriteLe32(rec_hdr + 16, payload_bytes);
    if (std::fwrite(rec_hdr, 1, sizeof(rec_hdr), file_) != sizeof(rec_hdr) ||
        (payload_bytes > 0 &&
         std::fwrite(frame.data(), 1, payload_bytes, file_) != payload_bytes)) {
      if (error) *error = "failed to write portable video frame";
      return false;
    }
    std::fflush(file_);
    frames_written_.fetch_add(1, std::memory_order_relaxed);
    bytes_written_.fetch_add(sizeof(rec_hdr) + payload_bytes,
                             std::memory_order_relaxed);
    return true;
  }

  bool Finalize(std::string* error) override {
    if (!file_) return true;
    const bool flush_ok = (std::fflush(file_) == 0);
    const bool close_ok = (std::fclose(file_) == 0);
    file_ = nullptr;
    if (!flush_ok || !close_ok) {
      if (error) *error = "failed to flush/close portable video track";
      return false;
    }
    return true;
  }

  uint32_t output_width() const noexcept override { return output_width_; }
  uint32_t output_height() const noexcept override { return output_height_; }
  uint64_t bytes_written() const noexcept override {
    return bytes_written_.load(std::memory_order_relaxed);
  }
  uint64_t frames_written() const noexcept override {
    return frames_written_.load(std::memory_order_relaxed);
  }
  std::string codec_name() const override { return "portable_raw"; }
  std::string mime_type() const override { return "application/octet-stream"; }
  std::string file_extension() const override { return ".bin"; }
  bool playable_in_browser() const noexcept override { return false; }

 private:
  FILE* file_{nullptr};
  uint32_t output_width_{0};
  uint32_t output_height_{0};
  std::atomic<uint64_t> frames_written_{0};
  std::atomic<uint64_t> bytes_written_{0};
};

}  // namespace

std::unique_ptr<VideoTrackWriter> CreateDefaultVideoTrackWriter() {
  return std::make_unique<PortableVideoTrackWriter>();
}

bool IsHardwareVideoEncoderAvailable() noexcept { return false; }

std::string DefaultVideoEncoderBackendName() { return "portable_raw"; }

std::string DefaultVideoFileExtension() { return ".bin"; }

}  // namespace vision
