#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "theia/VisionObservation.hpp"
#include "theia/WireCodec.hpp"

#if !defined(THEIA_WPILIB_SHIM)
#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/units/time.hpp>
#include <wpi/util/array.hpp>
#endif

namespace theia {

// Default liveness watchdog window: Theia's heartbeat must advance within
// 250 ms or fused vision measurements are gated off.
inline constexpr int64_t kDefaultHeartbeatTimeoutMs = 250;
// Maximum observation age before rejecting stale poses (matches Theia's
// 500 ms stale-frame threshold).
inline constexpr int64_t kDefaultMaxObservationAgeMs = 500;
// Maximum tolerated future timestamp skew from NT4 RTT clock-sync jitter.
inline constexpr int64_t kDefaultMaxFutureSkewMs = 50;
// Minimum per-axis XY translation standard deviation floor (meters) so
// near-zero variances cannot pin a pose estimator to one bad solve.
inline constexpr double kDefaultMinXyStdM = 0.01;
// Minimum heading standard deviation floor (radians).
inline constexpr double kDefaultMinYawStdRad = 0.005;
// Default multiplier applied to max(std_x_m, std_y_m) for 3D pose estimators.
inline constexpr double kDefaultZStdScale = 1.0;
// Minimum Z translation standard deviation floor (meters) for 3D pose estimators.
inline constexpr double kDefaultMinZStdM = kDefaultMinXyStdM;
// Maximum accepted IPPE pose ambiguity ratio for single-tag solves.
inline constexpr double kDefaultMaxSingleTagAmbiguity = 0.25;
// Maximum accepted |pose_z_m| (meters) to reject airborne or flipped 3D solves
// on a planar FRC field. Set <= 0.0 to disable.
inline constexpr double kDefaultMaxPoseZM = 0.75;
// Default NT4 subscriber pollStorage depth for queued VisionObservations.
inline constexpr unsigned int kDefaultPollStorage = 8u;
// Minimum squared quaternion norm below which orientation is degenerate.
inline constexpr double kMinQuaternionNormSq = 1e-12;

// Designated-initializer-friendly configuration for TheiaVision.
// Defaults are fail-closed for FRC competition safety.
struct Config {
  std::string table_prefix{kDefaultTablePrefix};
  int64_t heartbeat_timeout_ms{kDefaultHeartbeatTimeoutMs};
  int64_t max_observation_age_ms{kDefaultMaxObservationAgeMs};
  int64_t max_future_skew_ms{kDefaultMaxFutureSkewMs};
  // Optional 16-char lowercase hex field layout hash prefix matching
  // `<prefix>/field_layout_hash`. Empty disables layout hash enforcement.
  std::string expected_layout_hash{};
  double min_xy_std_m{kDefaultMinXyStdM};
  double min_yaw_std_rad{kDefaultMinYawStdRad};
  // Multiplier and floor used to synthesize the Z standard deviation for 3D
  // pose estimators (`PoseEstimate::StdDevs3d()`).
  double z_std_scale{kDefaultZStdScale};
  double min_z_std_m{kDefaultMinZStdM};
  // When false (default), observations with stddevs below the configured floor
  // are rejected. When true, positive finite stddevs below the floor are
  // clamped up to the floor.
  bool clamp_std_devs{false};
  double max_single_tag_ambiguity{kDefaultMaxSingleTagAmbiguity};
  // Maximum accepted |pose_z_m| in meters; set <= 0.0 to disable Z gating.
  double max_pose_z_m{kDefaultMaxPoseZM};
  // Competition safety lockouts: refuse synthetic demo or recorded replay
  // observations unless explicitly opted in.
  bool allow_demo_source{false};
  bool allow_replay_source{false};
  unsigned int poll_storage{kDefaultPollStorage};
};

// Diagnostic reason why a vision poll or individual observation was rejected.
enum class RejectionReason : uint8_t {
  kNone = 0,
  kNotConnected,
  kUnhealthy,
  kDisagreementAlert,
  kLayoutHashMismatch,
  kDisallowedSource,
  kInvalidObservation,
  kDuplicateTimestamp,
  kStaleTimestamp,
  kFutureTimestamp,
  kNonFiniteValues,
  kInvalidQuaternion,
  kInvalidStdDevs,
  kStdDevBelowFloor,
  kHighAmbiguity,
  kPoseOutOfZBounds,
};

constexpr std::string_view RejectionReasonToString(
    RejectionReason reason) noexcept {
  switch (reason) {
    case RejectionReason::kNone:
      return "none";
    case RejectionReason::kNotConnected:
      return "not_connected";
    case RejectionReason::kUnhealthy:
      return "unhealthy";
    case RejectionReason::kDisagreementAlert:
      return "disagreement_alert";
    case RejectionReason::kLayoutHashMismatch:
      return "layout_hash_mismatch";
    case RejectionReason::kDisallowedSource:
      return "disallowed_source";
    case RejectionReason::kInvalidObservation:
      return "invalid_observation";
    case RejectionReason::kDuplicateTimestamp:
      return "duplicate_timestamp";
    case RejectionReason::kStaleTimestamp:
      return "stale_timestamp";
    case RejectionReason::kFutureTimestamp:
      return "future_timestamp";
    case RejectionReason::kNonFiniteValues:
      return "non_finite_values";
    case RejectionReason::kInvalidQuaternion:
      return "invalid_quaternion";
    case RejectionReason::kInvalidStdDevs:
      return "invalid_std_devs";
    case RejectionReason::kStdDevBelowFloor:
      return "std_dev_below_floor";
    case RejectionReason::kHighAmbiguity:
      return "high_ambiguity";
    case RejectionReason::kPoseOutOfZBounds:
      return "pose_out_of_z_bounds";
    default:
      return "unknown";
  }
}

// Validated, safety-gated robot pose estimate ready for odometry fusion.
struct PoseEstimate {
  wpi::math::Pose3d pose3d{};
  wpi::math::Pose2d pose2d{};
  wpi::units::second_t timestamp_sec{0.0};
  wpi::util::array<double, kPose2dStdDevCount> std_devs{0.0, 0.0, 0.0};
  // Synthesized Z translation standard deviation (meters) for 3D pose
  // estimators, computed from Config::z_std_scale and Config::min_z_std_m.
  double z_std_m{0.0};
  double ambiguity{0.0};
  int32_t tag_count{0};
  std::vector<int32_t> tag_ids;
  ObservationSource source{ObservationSource::kLive};
  VisionObservation raw{};

  // Returns 3D standard deviations [x_m, y_m, z_m, yaw_rad] for WPILib
  // PoseEstimator3d::AddVisionMeasurement(). Uses configured `z_std_m` when
  // positive/finite; otherwise falls back to max(x_m, y_m).
  wpi::util::array<double, kPose3dStdDevCount> StdDevs3d() const noexcept {
    const double eff_z = (std::isfinite(z_std_m) && z_std_m > 0.0)
                             ? z_std_m
                             : std::max(std_devs[0], std_devs[1]);
    return wpi::util::array<double, kPose3dStdDevCount>{std_devs[0], std_devs[1],
                                                        eff_z, std_devs[2]};
  }

  // Computes 3D standard deviations with an explicit scale and floor override.
  // Non-finite or non-positive overrides fail safe to defaults.
  wpi::util::array<double, kPose3dStdDevCount> StdDevs3d(
      double z_std_scale, double min_z_std_m) const noexcept {
    const double eff_scale =
        (std::isfinite(z_std_scale) && z_std_scale > 0.0) ? z_std_scale
                                                          : kDefaultZStdScale;
    const double eff_min =
        (std::isfinite(min_z_std_m) && min_z_std_m > 0.0) ? min_z_std_m
                                                          : kDefaultMinZStdM;
    const double eff_z =
        std::max(eff_min, eff_scale * std::max(std_devs[0], std_devs[1]));
    return wpi::util::array<double, kPose3dStdDevCount>{std_devs[0], std_devs[1],
                                                        eff_z, std_devs[2]};
  }

  constexpr bool IsMultiTag() const noexcept { return tag_count >= 2; }
};

// Snapshot of per-camera NT4 telemetry under `<prefix>/<sanitized_slug>/*`.
struct CameraStatus {
  std::string camera_name;
  std::string topic_slug;
  bool healthy{false};
  bool has_target{false};
  std::string pose_trust;
  int32_t tag_count{0};
  double fps{0.0};
  double latency_ms{0.0};
  double reproj_rms_px{0.0};
  double ambiguity{0.0};
  int64_t heartbeat{0};
};

// Snapshot of global Theia coprocessor health, field layout, fusion agreement,
// source mode, and client safety-gate counters.
struct SystemStatus {
  bool connected{false};
  bool server_healthy{false};
  bool healthy{false};
  bool disagreement_alert{false};
  double disagreement_m{0.0};
  double disagreement_deg{0.0};
  bool demo_mode{false};
  bool replay_mode{false};
  std::string source;
  bool source_allowed{false};
  std::string field_layout_name;
  std::string field_layout_version;
  std::string field_layout_hash;
  std::string layout_error;
  bool layout_matches_expected{true};
  std::vector<std::string> contributing_cameras;
  int64_t latest_heartbeat{0};
  int64_t heartbeat_age_ms{-1};
  uint64_t accepted_count{0};
  uint64_t rejected_count{0};
  RejectionReason last_rejection_reason{RejectionReason::kNone};
};

namespace detail {

// Overflow-safe duration conversions for user-configured millisecond bounds.
constexpr int64_t SaturatingMsToNs(int64_t ms) noexcept {
  if (ms >= std::numeric_limits<int64_t>::max() / kNsPerMs) {
    return std::numeric_limits<int64_t>::max();
  }
  if (ms <= std::numeric_limits<int64_t>::min() / kNsPerMs) {
    return std::numeric_limits<int64_t>::min();
  }
  return ms * kNsPerMs;
}

constexpr int64_t SaturatingMsToUs(int64_t ms) noexcept {
  if (ms >= std::numeric_limits<int64_t>::max() / kUsPerMs) {
    return std::numeric_limits<int64_t>::max();
  }
  if (ms <= std::numeric_limits<int64_t>::min() / kUsPerMs) {
    return std::numeric_limits<int64_t>::min();
  }
  return ms * kUsPerMs;
}

// Safely converts a non-negative double-valued nanosecond_t to int64_t without
// UB on non-finite, negative, or out-of-range values.
inline bool TryNanosecondsToInt64(wpi::units::nanosecond_t t,
                                  int64_t* out_ns) noexcept {
  const double raw = t.value();
  // 2^63 is exactly representable in IEEE-754 double; strictly less than 2^63
  // and >= 0 ensures exact non-negative conversion to int64_t without UB or
  // signed timestamp-subtraction overflow.
  constexpr double kMaxI64ExclusiveAsDouble = 9223372036854775808.0;
  if (!std::isfinite(raw) || raw < 0.0 || raw >= kMaxI64ExclusiveAsDouble) {
    return false;
  }
  *out_ns = static_cast<int64_t>(raw);
  return true;
}

inline bool IsObservationSourceAllowedByConfig(
    ObservationSource source, const Config& config) noexcept {
  switch (source) {
    case ObservationSource::kLive:
      return true;
    case ObservationSource::kDemo:
      return config.allow_demo_source;
    case ObservationSource::kReplay:
      return config.allow_replay_source;
    default:
      return false;
  }
}

}  // namespace detail

}  // namespace theia
