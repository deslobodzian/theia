#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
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
// Default disk budget (256 MiB) and async writer queue depth for FrameRecorder.
inline constexpr uint64_t kDefaultRecordingMaxBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr double kDefaultRecordingSampleHz = 2.0;
inline constexpr double kDefaultRecordingRejectedHz = 2.0;
// Minimum positive recording rate (1 frame / day) to avoid int64_t period
// overflow when converting Hz to nanoseconds.
inline constexpr double kMinPositiveRecordingHz = 1.0 / 86400.0;
inline constexpr size_t kDefaultRecordingMaxQueueSize = 8;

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

// Thread-safe, bounded disk frame recorder writing
// `<dir>/<YYYYMMDDTHHMMSSZ>_<monotonic_ns>_<camera>_<reason>.{bmp,json}`.
// Scans existing disk usage on startup, offloads MaybeRecord() disk I/O to a
// bounded async writer thread, and prunes oldest pairs FIFO when exceeding
// `max_bytes`.
class FrameRecorder {
 public:
  struct Options {
    std::filesystem::path output_dir;
    uint64_t max_bytes{kDefaultRecordingMaxBytes};
    double sample_hz{kDefaultRecordingSampleHz};
    double rejected_hz{kDefaultRecordingRejectedHz};
    size_t max_queue_size{kDefaultRecordingMaxQueueSize};
  };

  explicit FrameRecorder(Options options);
  ~FrameRecorder();

  FrameRecorder(const FrameRecorder&) = delete;
  FrameRecorder& operator=(const FrameRecorder&) = delete;

  // Enqueues a frame + sidecar JSON for async disk write if per-camera
  // rate-limited budget and bounded queue allow. Non-blocking on disk I/O.
  bool MaybeRecord(const Frame& frame, const FrameResult& result,
                   const PipelineConfig& config,
                   std::optional<Pose2d> truth = std::nullopt);

  // Flushes any pending async writes, then forces immediate synchronous
  // recording (used by UI snapshot / manual capture button).
  // Prunes oldest recorded pairs if needed to stay within `max_bytes`.
  bool WriteNow(const Frame& frame, const FrameResult& result,
                const PipelineConfig& config, std::string_view reason,
                std::optional<Pose2d> truth = std::nullopt);

  // Flushes any pending async writes, then deletes a recorded pair by stem ID
  // or filename, safely rejecting path traversal.
  bool DeleteRecording(std::string_view id_or_filename);

  // Blocks until all queued MaybeRecord writes have finished hitting disk.
  void Flush();

  const std::filesystem::path& output_dir() const noexcept {
    return options_.output_dir;
  }
  uint64_t max_bytes() const noexcept { return options_.max_bytes; }
  uint64_t frames_written() const noexcept {
    return frames_written_.load(std::memory_order_relaxed);
  }
  uint64_t bytes_written() const noexcept {
    return bytes_written_.load(std::memory_order_relaxed);
  }

 private:
  struct PendingWrite {
    Frame frame;
    FrameResult result;
    PipelineConfig config;
    std::string reason;
    std::optional<Pose2d> truth;
  };

  struct CameraRateState {
    int64_t last_sampled_ns{0};
    int64_t last_rejected_ns{0};
  };

  void WriterLoop();
  void FlushQueueLocked(std::unique_lock<std::mutex>& queue_lock);
  void ScanExistingDiskLocked();
  void PruneOldestDiskLocked(uint64_t incoming_bytes);
  bool WriteEncodedDiskLocked(const Frame& frame,
                              const std::vector<uint8_t>& bmp,
                              const std::string& json_str,
                              const PipelineConfig& config,
                              std::string_view reason);
  bool WriteNowDiskLocked(const Frame& frame, const FrameResult& result,
                          const PipelineConfig& config, std::string_view reason,
                          std::optional<Pose2d> truth);

  Options options_;
  // queue_mu_ guards the in-memory async queue and rate limiter; MaybeRecord()
  // only ever acquires queue_mu_ and never blocks on disk I/O.
  // disk_mu_ guards all filesystem writes, prunes, scans, deletes, write_seq_,
  // and gray_scratch_. Neither lock is ever nested inside the other.
  mutable std::mutex queue_mu_;
  mutable std::mutex disk_mu_;
  std::condition_variable queue_cv_;
  std::condition_variable flush_cv_;
  std::deque<PendingWrite> write_queue_;
  bool stopping_{false};
  bool write_in_progress_{false};
  std::thread writer_thread_;
  std::map<std::string, CameraRateState> rate_by_camera_;
  uint64_t write_seq_{0};
  std::atomic<uint64_t> frames_written_{0};
  std::atomic<uint64_t> bytes_written_{0};
  std::vector<uint8_t> gray_scratch_;
};

// Loads all recorded `<stem>.{bmp,png}` + `<stem>.json` pairs in a directory.
std::vector<RecordedFrameEntry> LoadRecordedFrames(
    const std::filesystem::path& dir);

// Deletes a recorded `<stem>.{bmp,png,json}` pair in `dir` by stem or filename.
bool DeleteRecordedFrame(const std::filesystem::path& dir,
                         std::string_view id_or_filename,
                         uint64_t* bytes_freed = nullptr);

}  // namespace vision
