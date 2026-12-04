#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"

namespace vision {

// Format version 2: detector-agnostic and camera-model-agnostic sidecar JSON.
// Supports Pinhole, Brown-Conrady (5/8 coeff), and Kannala-Brandt fisheye, as
// well as both gpu-apriltags and CPU AprilTag (plus extensible object detections).
inline constexpr int kRecordingFormatVersion = 2;

struct RecordedFrameEntry {
  std::string id;
  std::filesystem::path image_path;
  std::filesystem::path json_path;
  nlohmann::json metadata;
};

nlohmann::json BuildFrameSidecarJson(const FrameResult& result,
                                     const PipelineConfig& config,
                                     std::string_view reason,
                                     std::optional<Pose2d> truth = std::nullopt);

// Bounded disk frame recorder writing `<dir>/<capture_ns>_<reason>.{bmp,json}`.
class FrameRecorder {
 public:
  struct Options {
    std::filesystem::path output_dir;
    uint64_t max_bytes{256ULL * 1024ULL * 1024ULL};
    double sample_hz{2.0};
    double rejected_hz{2.0};
  };

  explicit FrameRecorder(Options options);

  // Records a frame + sidecar JSON if rate-limited budget and max_bytes allow.
  // Returns true if written.
  bool MaybeRecord(const Frame& frame, const FrameResult& result,
                   const PipelineConfig& config,
                   std::optional<Pose2d> truth = std::nullopt);

  // Forces immediate recording (used by UI snapshot / manual capture button).
  bool WriteNow(const Frame& frame, const FrameResult& result,
                const PipelineConfig& config, std::string_view reason,
                std::optional<Pose2d> truth = std::nullopt);

  uint64_t frames_written() const noexcept {
    return frames_written_.load(std::memory_order_relaxed);
  }
  uint64_t bytes_written() const noexcept {
    return bytes_written_.load(std::memory_order_relaxed);
  }

 private:
  Options options_;
  int64_t last_sampled_ns_{0};
  int64_t last_rejected_ns_{0};
  std::atomic<uint64_t> frames_written_{0};
  std::atomic<uint64_t> bytes_written_{0};
  std::vector<uint8_t> gray_scratch_;
};

// Loads all recorded `<stem>.{bmp,png}` + `<stem>.json` pairs in a directory.
std::vector<RecordedFrameEntry> LoadRecordedFrames(
    const std::filesystem::path& dir);

}  // namespace vision
