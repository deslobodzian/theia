#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/chassis_velocity_history.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/gyro_history.hpp"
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
// Conservative finite yaw standard deviation (rad) emitted when an external
// IMU prior constrained the solve and visual-only yaw information is
// unobservable or non-positive, preventing gyro double-counting in downstream
// pose estimators (e.g., WPILib SwerveDrivePoseEstimator).
inline constexpr double kImuConstrainedFallbackYawStdRad = 100.0;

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
  // Measured calibration RMS reprojection error (px); <= 0 uses the default
  // vision::kCornerSystematicSigmaPx floor.
  double calibration_reproj_error_px{0.0};
  std::optional<CameraExtrinsics> extrinsics{std::nullopt};
  FrameResult result{};
  // Mount uncertainty and post-solve pose sanity gate bounds (defaulted from
  // core/detector.hpp to maintain parity with AprilTagStage).
  double mount_translation_std_m{vision::kDefaultMountTranslationStdM};
  double mount_angle_std_rad{vision::kDefaultMountAngleStdRad};
  double field_margin_m{vision::kDefaultFieldMarginM};
  double max_robot_z_m{vision::kDefaultMaxRobotZM};
  double max_robot_tilt_rad{vision::kDefaultMaxRobotTiltRad};
  double max_reproj_error_px{vision::kDefaultMaxReprojErrorPx};
  double floor_z_m{vision::kDefaultFloorZM};
  // Relative fusion weight [0.05, 1.0] applied when this camera solves from a
  // single AprilTag (non-finite / out-of-range values fall back to default).
  double single_tag_trust_scale{vision::kDefaultSingleTagTrustScale};
  // Optional pre-fusion exclusion reason (e.g., "timestamp_spread" set by
  // SelectSynchronizedCameraFrames() for unmatched cameras in a partial match)
  // so unmatched cameras do not override newest-timestamp alignment.
  std::string pre_exclude_reason;
};

struct SynchronizedSelection {
  std::vector<PerCameraFusionInput> inputs;
  int64_t newest_cap_ns{0};
  size_t matched_count{0};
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
  // Sightlines must follow the synchronized pose even with video paused.
  std::vector<int32_t> visible_tag_ids;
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
  std::vector<std::string> quarantined_cameras;
  std::vector<std::string> quarantined_camera_keys;
  std::vector<PerCameraPoseSnapshot> per_camera_poses;
  double max_disagreement_m{0.0};
  double max_disagreement_deg{0.0};
  double disagreement_threshold_m{kDefaultFusionDisagreementThresholdM};
  double disagreement_threshold_deg{kDefaultFusionDisagreementThresholdDeg};
  bool disagreement_alert{false};
  // Rolling fused-pose publish rate (Hz), wall compute time of
  // ComputeMultiCameraFusion (us), and host capture-midpoint-to-fusion
  // latency (ms) populated by VisionServer::FusionAndNtLoop().
  double fusion_hz{0.0};
  double fusion_compute_us{0.0};
  double capture_to_fusion_ms{0.0};
  std::optional<Pose2d> truth;
};

struct FusedStdDevScales {
  double position_scale{1.0};
  double yaw_scale{1.0};
};

// Tracks which camera frames already reached the robot in a fused observation.
//
// Staggered cameras each trigger a fusion that pairs the new frame with the
// siblings' previous frames, so one frame can appear in several consecutive
// observations. Robot pose estimators treat observations as independent, so
// publishing the full joint precision each time would count that frame
// repeatedly. Scaling position and yaw std devs separately by
// sqrt(total_weight / new_weight) makes each observation carry only the
// information of its unpublished frames (preventing e.g. a new single-tag frame
// from double-counting an already-published multi-tag camera's tight yaw).
class FusedFrameReuseTracker {
 public:
  // Std-dev multipliers (>= 1) for `fused`, or nullopt when every contributing
  // frame was already published. `inputs` must be the inputs `fused` came from.
  std::optional<FusedStdDevScales> StdDevScales(
      const std::vector<PerCameraFusionInput>& inputs,
      const FusionSnapshot& fused) const;
  void MarkPublished(const std::vector<PerCameraFusionInput>& inputs,
                     const FusionSnapshot& fused);
  // Forgets history when capture time jumps backward (e.g. a replay loop).
  void ResetIfClockRewound(int64_t timestamp_ns, int64_t max_rewind_ns);
  // Clears history on transport disconnect/reconnect so the peer receives full
  // precision immediately on the next session.
  void Reset() noexcept;
  int64_t last_published_timestamp_ns() const noexcept {
    return last_published_timestamp_ns_;
  }

 private:
  int64_t last_published_timestamp_ns_{0};
  std::unordered_map<std::string, int64_t> last_published_capture_ns_;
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

// Selects synchronized recent frames across cameras within `sync_window_ns`,
// restricting candidate anchors to a tight recency window behind the newest
// live camera frame (whether tag-bearing or tagless) and never resurrecting an
// older tag-bearing frame from a camera whose newest received frame is newer
// and tagless/invalid (preventing stale-anchor lock-in during spins). Within
// the recency window, maximizes matched camera count (>= 2) and breaks ties by
// newest anchor timestamp. On a partial match (2 <= matched_count < eligible),
// marks unmatched otherwise-eligible cameras with
// `pre_exclude_reason = "timestamp_spread"` and computes `newest_cap_ns` across
// matched/valid-pose cameras only.
SynchronizedSelection SelectSynchronizedCameraFrames(
    const std::vector<PerCameraFusionInput>& latest_inputs,
    const std::vector<std::vector<FrameResult>>& per_cam_recent,
    int64_t now_ns,
    double stale_threshold_ms,
    int64_t sync_window_ns);

// Computes per-camera pose summaries, pairwise disagreement metrics, consensus
// outlier exclusion (for N >= 3), optional gyro/chassis-velocity SE(2)
// propagation across asynchronous camera timestamps, and a fused multi-camera
// robot pose (via gpu_apriltags::solve_multi_camera with inverse-variance
// SE(2)/SE(3) fallback).
FusionSnapshot ComputeMultiCameraFusion(
    const std::vector<PerCameraFusionInput>& inputs,
    const FieldLayout& layout,
    double threshold_m,
    double threshold_deg,
    const gpu_apriltags::ImuPrior* imu_prior = nullptr,
    double max_fresh_age_ms = vision::kStaleFrameThresholdMs,
    double max_sync_spread_ms = kDefaultMaxSyncSpreadMs,
    int64_t reference_now_ns = 0,
    const GyroHistoryBuffer* gyro_history = nullptr,
    const ChassisVelocityHistoryBuffer* chassis_velocity = nullptr);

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
