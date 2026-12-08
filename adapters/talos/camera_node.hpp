#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

#include "core/camera_source.hpp"
#include "core/field_layout.hpp"
#include "geometry/geometry_generated.h"
#include "talOS/node/node.h"
#include "vision/vision_generated.h"

namespace vision {
class DetectorBackend;
struct PipelineConfig;
}  // namespace vision

namespace talos_vision {

// Reusable talOS camera node built on top of @vision//core.
//
// Publishes geometry::PoseObservation on /<name>/state and vision::VisionStatus
// on /<name>/status. Compatible with both standalone talos_vision TOML and
// 2026-robot subsystem TOML schemas.
//
// Construction validates configuration and registers endpoints only:
// `--describe` never opens hardware, spawns workers, or compiles GPU shaders.
// Real-time update() does bounded, non-blocking work: rasterized simulation and
// live camera capture/detection run strictly on a dedicated background worker
// thread.
class CameraNode {
 public:
  using SourceFactory = std::function<std::unique_ptr<vision::CameraSource>(
      const vision::CameraSourceConfig&)>;

  static constexpr double kDefaultMinXyStdM = 0.02;
  static constexpr double kDefaultMinYawStdRad = 0.035;
  static constexpr double kDefaultMaxReprojErrorPx = 3.5;
  static constexpr std::size_t kMaxQueuedFrames = 256;

  // `layout_override`, when set, bypasses field_layout_path (tests/custom C++).
  // `source_factory`, when set, replaces platform/recorded capture (tests).
  // `backend`, when set, replaces the configured detector backend (tests).
  explicit CameraNode(talos::Node& node,
                      std::optional<vision::FieldLayout> layout_override = {},
                      SourceFactory source_factory = {},
                      std::shared_ptr<vision::DetectorBackend> backend = {});
  ~CameraNode();

  CameraNode(const CameraNode&) = delete;
  CameraNode& operator=(const CameraNode&) = delete;

  static bool CanCapture(bool simulated, std::string_view device) noexcept;

  static std::optional<std::uint64_t> CorrectCaptureTimestamp(
      std::uint64_t capture_ns, std::uint64_t offset_ns,
      std::uint64_t lag_ns = 0) noexcept;

  // Returns the capture timestamp (ns) of the frame currently being processed
  // on this thread inside VisionPipeline::ProcessFrame (for test backends).
  static std::uint64_t CurrentDetectFrameCaptureNs() noexcept;

  // Exposed for testing deferred initialization and parsed config verification.
  bool pipeline_initialized() const noexcept;
  const vision::PipelineConfig& pipeline_config() const noexcept;
  const vision::CameraSourceConfig& capture_config() const noexcept;
  std::uint64_t latency_offset_ns() const noexcept;
  std::uint64_t sim_timestamp_lag_ns() const noexcept;
  bool rasterize() const noexcept;
  bool simulated() const noexcept;

  bool WaitForSimWorker(std::chrono::milliseconds timeout);
  bool WaitForLiveWorker(std::chrono::milliseconds timeout);

  void update();

  static_assert(sizeof(vision::VisionStatus) == 112);
  static_assert(sizeof(geometry::PoseObservation) == 64);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace talos_vision
