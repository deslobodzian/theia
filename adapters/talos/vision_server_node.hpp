#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "geometry/geometry_generated.h"
#include "talOS/node/node.h"
#include "vision/vision_generated.h"
#include "world/world_generated.h"

namespace talos_vision {

// Managed multi-camera Theia VisionServer node for talOS robots.
//
// Owns all configured cameras, AprilTag + object detection, calibration,
// recording, and the standalone Web UI (:5806 by default), publishing directly
// over native talOS IPC without NetworkTables:
//   - /<name>/state/<cam>       (geometry::PoseObservation, per camera)
//   - /<name>/status            (vision::VisionStatus, aggregate)
//   - /<name>/event/detections  (world::ObjectDetectionFrame, FNV-1a camera_id)
//
// Optional inbound talOS subscriptions:
//   - imu_yaw_topic             (geometry::OdometrySample, active when use_imu_prior)
//   - /sim/state/chassis        (sim::ChassisPose, in --sim)
//   - /sim/state                (geometry::OdometrySample fallback, in --sim)
//   - /sim/state/vision         (sim::VisionVisibility 64-bit tag mask, in --sim)
//
// Construction validates all TOML parameters and registers all IPC endpoints
// before checking `node.describing()`. Under `--describe`, no cameras are
// opened, no HTTP sockets are bound, and no background threads or temp files
// are created.
class VisionServerNode {
 public:
  explicit VisionServerNode(talos::Node& node);
  ~VisionServerNode();

  VisionServerNode(const VisionServerNode&) = delete;
  VisionServerNode& operator=(const VisionServerNode&) = delete;

  void update();

  // Introspection helpers for unit/integration tests.
  std::uint16_t http_port() const noexcept;
  bool server_started() const noexcept;
  const std::vector<std::string>& camera_names() const noexcept;
  std::filesystem::path effective_runtime_config_path() const;

  static_assert(sizeof(vision::VisionStatus) == 112);
  static_assert(sizeof(geometry::PoseObservation) == 64);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace talos_vision
