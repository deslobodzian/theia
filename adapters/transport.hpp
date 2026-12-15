#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/detector.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {

struct CameraTelemetry {
  uint32_t camera_id{0};
  std::string camera_name{"camera"};
  bool healthy{false};
  uint64_t frames_captured{0};
  uint64_t frames_processed{0};
  uint64_t frames_dropped{0};
  double fps{0.0};
  double latency_ms{0.0};
  uint32_t visible_tag_count{0};
  bool controls_applied{true};
};

// Protocol-agnostic transport interface implemented by NetworkTables 4, talOS,
// WebSocket UI, or custom bridges.
class VisionTransportAdapter {
 public:
  virtual ~VisionTransportAdapter() = default;
  virtual std::string name() const = 0;
  virtual bool is_connected() const = 0;
  virtual void PublishFrame(const FrameResult& result,
                            const CameraTelemetry& status) = 0;
  virtual std::optional<gpu_apriltags::ImuPrior> LatestImuPrior() const {
    return std::nullopt;
  }
  virtual std::optional<gpu_apriltags::ImuPrior> LatestImuPriorAt(
      int64_t /*effective_capture_ns*/) const {
    return LatestImuPrior();
  }
};

}  // namespace vision
