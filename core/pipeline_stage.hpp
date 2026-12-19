#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {

struct StageContext {
  const Frame& frame;
  const uint8_t* gray8{nullptr};
  uint32_t gray_stride{0};
  size_t gray_backing_bytes{0};
  const gpu_apriltags::CameraModel& camera_model;
  std::optional<CameraExtrinsics> extrinsics{std::nullopt};
  const FieldLayout& layout;
  const gpu_apriltags::ImuPrior* imu_prior{nullptr};
  const gpu_apriltags::RollingShutterMotion* rolling_shutter{nullptr};
  bool calibrated{false};
  double calibration_reproj_error_px{0.0};
  int64_t effective_capture_ns{0};
  const PipelineConfig* pipeline_config{nullptr};
};

class PipelineStage {
 public:
  virtual ~PipelineStage() = default;

  virtual std::string id() const = 0;
  // Canonical kinds: "apriltag", "ml_object", "ml_depth", "color", "custom"
  virtual std::string kind() const = 0;
  virtual void Configure(const nlohmann::json& config) = 0;
  virtual void Process(const StageContext& ctx, FrameResult& in_out) = 0;
  virtual std::string last_error() const { return ""; }
};

void RegisterStageFactory(std::string kind, StageFactory factory);
bool IsRegisteredPipelineStageKind(std::string_view kind);
bool ValidatePipelineStageSpec(const PipelineStageSpec& spec,
                               std::string* error = nullptr);
std::shared_ptr<PipelineStage> CreatePipelineStage(
    const PipelineStageSpec& spec, std::string* error = nullptr);
uint64_t AprilTagBackendBuildCountForTesting() noexcept;

}  // namespace vision
