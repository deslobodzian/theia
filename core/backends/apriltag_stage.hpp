#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

#include "core/detector.hpp"
#include "core/pipeline_stage.hpp"

namespace vision {

// Encapsulates AprilTag detection (GPU Metal or CPU AprilTag3), tag
// validation, single-tag / multi-tag / IMU-prior pose solving, configurable
// ambiguity rejection / warning / single-tag rejection, extrinsics validity
// check, and pose sanity gates as a swappable PipelineStage.
class AprilTagStage final : public PipelineStage {
 public:
  explicit AprilTagStage(
      std::string id = "apriltag",
      std::shared_ptr<DetectorBackend> custom_backend = nullptr,
      const DetectorSettings& initial_settings = {},
      const gpu_apriltags::CameraModel& initial_camera = {},
      ThreadInitHook on_thread_start = {});
  ~AprilTagStage() override = default;

  std::string id() const override { return id_; }
  std::string kind() const override { return "apriltag"; }

  void Configure(const nlohmann::json& config) override;
  void Process(const StageContext& ctx, FrameResult& in_out) override;
  std::string last_error() const override;

  std::string ActiveBackendName() const;
  bool custom_backend_injected() const;

  static std::string PredictBackendName(const DetectorSettings& settings);
  static bool ValidateConfig(const nlohmann::json& config,
                             std::string* error = nullptr);
  static uint64_t BackendBuildCountForTesting() noexcept;

 private:
  void RebuildBackendLocked(const DetectorSettings& settings,
                            const gpu_apriltags::CameraModel& camera_model,
                            const ThreadInitHook& on_thread_start);

  const std::string id_;

  mutable std::mutex config_mu_;
  nlohmann::json stage_patch_ = nlohmann::json::object();
  std::string active_backend_name_{"none"};
  std::string last_error_;

  mutable std::mutex process_mu_;
  std::shared_ptr<DetectorBackend> backend_;
  std::atomic<bool> custom_backend_injected_{false};
  bool gpu_fallback_active_{false};
  bool has_applied_settings_{false};
  DetectorSettings applied_settings_{};
  ThreadInitHook on_thread_start_;
};

}  // namespace vision
