#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/time.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision::server {

// Default inter-camera capture timestamp spread tolerance (ms) before lagging
// frames are excluded from joint fusion or flagged by ClockSync.
inline constexpr double kDefaultMaxSyncSpreadMs = 50.0;
// Default multi-camera pose disagreement thresholds (kept equal to
// vision::kDefaultDisagreementThresholdM / Deg in core/persistence.hpp).
inline constexpr double kDefaultFusionDisagreementThresholdM = 0.25;
inline constexpr double kDefaultFusionDisagreementThresholdDeg = 8.0;

struct PerCameraFusionInput {
  std::string stable_key;
  std::string name;
  uint32_t camera_id{0};
  bool enabled{true};
  bool fault_active{false};
  bool calibrated_for_resolution{true};
  double frame_period_ms{0.0};
  double frame_age_ms{0.0};
  int64_t capture_time_ns{0};
  std::string pose_trust{"invalid"};
  gpu_apriltags::CameraModel camera_model{};
  std::optional<CameraExtrinsics> extrinsics{std::nullopt};
  FrameResult result{};
};

struct PerCameraPoseSnapshot {
  std::string stable_key;
  std::string name;
  bool valid{false};
  bool included_in_fusion{false};
  std::string exclude_reason;
  Pose2d pose_2d{};
  Pose3d pose_3d{};
  uint32_t tag_count{0};
  std::string pose_trust{"invalid"};
  double ambiguity_ratio{0.0};
  double reproj_rms_px{0.0};
  double frame_age_ms{0.0};
};

struct FusionSnapshot {
  bool valid{false};
  int64_t timestamp_ns{0};
  Pose2d pose_2d{};
  Pose3d pose_3d{};
  double x_std_m{0.0};
  double y_std_m{0.0};
  double yaw_std_rad{0.0};
  double cov_xy_m2{0.0};
  std::vector<std::string> contributing_cameras;
  std::vector<std::string> contributing_camera_keys;
  std::vector<PerCameraPoseSnapshot> per_camera_poses;
  double max_disagreement_m{0.0};
  double max_disagreement_deg{0.0};
  double disagreement_threshold_m{kDefaultFusionDisagreementThresholdM};
  double disagreement_threshold_deg{kDefaultFusionDisagreementThresholdDeg};
  bool disagreement_alert{false};
  std::optional<Pose2d> truth;
};

struct ClockSyncSnapshot {
  bool shared_clock{true};
  std::string clock_domain{"monotonic_steady"};
  double spread_ms{0.0};
  std::string warning;
};

// Effective inter-camera timestamp sync window (ms), scaled modestly for
// slower cameras up to a bounded cap unless explicitly widened.
double EffectiveSyncSpreadMs(double max_sync_spread_ms, double max_period_ms);

// Computes per-camera pose summaries, pairwise disagreement metrics, and a
// fused multi-camera robot pose (via gpu_apriltags::solve_multi_camera with
// inverse-variance SE(2)/SE(3) fallback).
FusionSnapshot ComputeMultiCameraFusion(
    const std::vector<PerCameraFusionInput>& inputs,
    const FieldLayout& layout,
    double threshold_m,
    double threshold_deg,
    const gpu_apriltags::ImuPrior* imu_prior = nullptr,
    double max_fresh_age_ms = vision::kStaleFrameThresholdMs,
    double max_sync_spread_ms = kDefaultMaxSyncSpreadMs,
    int64_t reference_now_ns = 0);

ClockSyncSnapshot ComputeClockSync(
    const std::vector<PerCameraFusionInput>& inputs,
    bool shared_clock = true,
    const std::string& clock_domain = "monotonic_steady",
    double max_fresh_age_ms = vision::kStaleFrameThresholdMs,
    int64_t reference_now_ns = 0,
    double max_sync_spread_ms = kDefaultMaxSyncSpreadMs);

nlohmann::json ToJson(const FusionSnapshot& f);
nlohmann::json ToJson(const ClockSyncSnapshot& c);

}  // namespace vision::server
