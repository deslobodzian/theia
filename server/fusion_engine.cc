#include "server/fusion_engine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

namespace vision::server {
namespace {

// Upper cap on candidate anchor age relative to the newest live camera frame
// (`newest_live_ts`) in SelectSynchronizedCameraFrames(), preventing an older
// high-camera-count frame from preempting fresh frames after any camera drops
// tags or stalls.
constexpr int64_t kMaxAnchorRecencyWindowNs = 80LL * vision::kNsPerMs;
// Chi-squared / sigma gate threshold for multi-tag visual yaw vs external IMU
// yaw consistency.
constexpr double kImuYawConsistencyMaxSigma = 3.0;

// Upper cap and scaling multipliers for automatic slow-camera sync-spread
// widening in EffectiveSyncSpreadMs().
constexpr double kMaxAutoSyncSpreadCapMs = 100.0;
constexpr double kAutoSyncSpreadCapMultiplier = 2.0;
constexpr double kSyncSpreadFramePeriodFactor = 1.5;

// Minimum matched cameras required for synchronized multi-camera pairing and
// consensus clique selection.
constexpr size_t kMinPairedCameras = 2;
constexpr size_t kMinCamerasForOutlierConsensus = 3;
constexpr int kMinConsensusCliqueSize = 2;
// Bitmask width limit for exact Bron-Kerbosch clique search (64 cameras).
constexpr size_t kMaxConsensusBitmaskCameras = 64;
// Safety cap on enumerated maximal cliques for pathological graphs.
constexpr size_t kMaxEnumeratedCliques = 256;

// Per-camera pose uncertainty floors and single-tag trust downweighting used
// when weighting timestamps and falling back to inverse-variance SE(2) fusion.
constexpr double kMinInputXyStdM = vision::kDefaultMinXyStdM;
constexpr double kMinInputYawStdRad = vision::kDefaultMinYawStdRad;
constexpr double kMultiTagTrustScale = 1.0;
constexpr double kSingleTagTrustScale = vision::kDefaultSingleTagTrustScale;
constexpr uint32_t kMinMultiTagCount = 2;

double SanitizeSingleTagTrustScale(double raw_scale) noexcept {
  if (!std::isfinite(raw_scale) ||
      raw_scale < vision::kMinSingleTagTrustScale ||
      raw_scale > vision::kMaxSingleTagTrustScale) {
    return kSingleTagTrustScale;
  }
  return raw_scale;
}

// Worst-case FRC robot sprint speed and angular velocity used to inflate fused
// uncertainty across inter-camera timestamp spread when motion propagation is
// unavailable.
constexpr double kAssumedSpreadVelMps = 4.0;
constexpr double kAssumedSpreadYawRateRadS = 4.0;
// Residual odometry/wheel-slip modeling uncertainty when XY velocity skew is
// actively compensated via ChassisSpeeds: 5% of compensated displacement plus
// 0.25 m/s residual velocity error over half the spread window.
constexpr double kCompensatedXyDispResidualFraction = 0.05;
constexpr double kCompensatedXyResidualVelMps = 0.25;
// Residual angular-rate modeling uncertainty (rad/s) when yaw skew is
// compensated via ChassisSpeeds omega without an explicit gyro history.
constexpr double kCompensatedChassisYawResidualRateRadS = 0.15;

// Multi-camera joint SE(3) Levenberg-Marquardt solver iteration cap and soft
// planar-floor prior (weak yaw prior so AprilTags govern heading when no IMU
// heading is available, while constraining roll/pitch/Z to the arena floor).
constexpr int kMultiCameraMaxLmIters = 20;
constexpr double kPlanarPriorHeadingYawRad = 0.0;
constexpr double kPlanarPriorSigmaYawRad = 10.0;
constexpr double kPlanarPriorSigmaRollPitchRad = vision::kDefaultFloorTiltStdRad;
constexpr double kPlanarPriorSigmaZM = vision::kDefaultFloorZStdM;

// Minimum multi-camera fused output uncertainty floors (meters / radians).
constexpr double kMinFusedXyStdM = 0.015;
constexpr double kMinFusedYawStdRad = 0.01;

// Variance floor matching gpu_apriltags::resolve_imu_prior (1e-12 rad^2) and
// minimum visual-only yaw information (rad^-2) below which IMU-constrained
// solves fall back to kImuConstrainedFallbackYawStdRad.
constexpr double kMinPriorVarianceRad2 = 1e-12;
constexpr double kMinVisualYawInfoRadInv2 =
    1.0 / (kImuConstrainedFallbackYawStdRad * kImuConstrainedFallbackYawStdRad);

// Positive denominator floor for normalized clique tie-break metrics.
constexpr double kMinDisagreementNormFloor = 1e-6;

// Row-major indices into the 3x3 (x, y, yaw) covariance returned by
// gpu_apriltags::PoseWithCovariance::position_yaw_covariance().
constexpr size_t kCov3IdxXx = 0;
constexpr size_t kCov3IdxXy = 1;
constexpr size_t kCov3IdxYy = 4;
constexpr size_t kCov3IdxYawYaw = 8;

// Row-major indices into 6x6 left-tangent covariance
// [dt_x, dt_y, dt_z, dr_x, dr_y, dr_z].
constexpr size_t kCov6IdxXy = 0 * 6 + 1;
constexpr size_t kCov6IdxYawYaw = 5 * 6 + 5;

// Row-major indices of row 2 of a 3x3 rotation matrix R (body-Z in field frame
// is col 2, field-Z in body frame is row 2; R[8] = cos(tilt)).
constexpr size_t kMat3IdxR22 = 8;

double WrapAngleRad(double a) noexcept {
  if (!std::isfinite(a)) return 0.0;
  return std::atan2(std::sin(a), std::cos(a));
}

bool IsFinitePose2d(const Pose2d& p) noexcept {
  return std::isfinite(p.x_m) && std::isfinite(p.y_m) &&
         std::isfinite(p.yaw_rad);
}

bool IsFinitePose3d(const Pose3d& p) noexcept {
  return std::isfinite(p.x_m) && std::isfinite(p.y_m) && std::isfinite(p.z_m) &&
         std::isfinite(p.qw) && std::isfinite(p.qx) && std::isfinite(p.qy) &&
         std::isfinite(p.qz);
}

bool IsFiniteCorners(const std::array<std::array<double, 2>, 4>& c) noexcept {
  for (const auto& pt : c) {
    if (!std::isfinite(pt[0]) || !std::isfinite(pt[1])) return false;
  }
  return true;
}

bool IsValidCornerCov(const std::array<std::array<double, 3>, 4>& cov) noexcept {
  for (const auto& c : cov) {
    if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2]) ||
        c[0] < 0.0 || c[2] < 0.0) {
      return false;
    }
  }
  return true;
}

nlohmann::json Pose2dToJson(const Pose2d& p) {
  return {{"x_m", p.x_m}, {"y_m", p.y_m}, {"yaw_rad", p.yaw_rad}};
}

nlohmann::json Pose3dToJson(const Pose3d& p) {
  return {
      {"x_m", p.x_m}, {"y_m", p.y_m}, {"z_m", p.z_m},
      {"qw", p.qw},   {"qx", p.qx},   {"qy", p.qy},   {"qz", p.qz},
  };
}

// Maximum allowed lead of a frame capture timestamp ahead of reference_now_ns
// before rejecting the frame as "future_timestamp". Must exceed
// `kMaxLatencyOffsetMs` (500 ms) so a valid negative latency calibration
// (`effective_capture_ns = capture_ns - latency_offset_ns`) is never rejected,
// while still blocking genuinely jumped/corrupt future camera clocks.
constexpr int64_t kMaxFutureTimestampLeadNs =
    static_cast<int64_t>(vision::kMaxLatencyOffsetMs) * vision::kNsPerMs +
    250LL * vision::kNsPerMs;
// Upper bound on formatted clock-sync spread (ms) to avoid int64 overflow.
constexpr double kMaxFormattedSpreadMs = 1e12;

bool IsFutureTimestamp(int64_t capture_time_ns,
                       int64_t reference_now_ns) noexcept {
  if (reference_now_ns <= 0 || capture_time_ns <= 0) return false;
  if (capture_time_ns <= reference_now_ns) return false;
  const uint64_t lead_ns = static_cast<uint64_t>(capture_time_ns) -
                           static_cast<uint64_t>(reference_now_ns);
  return lead_ns > static_cast<uint64_t>(kMaxFutureTimestampLeadNs);
}

double EffectiveFrameAgeMs(const PerCameraFusionInput& in,
                           int64_t reference_now_ns) noexcept {
  if (reference_now_ns > 0 && in.capture_time_ns > 0) {
    if (in.capture_time_ns >= reference_now_ns) return 0.0;
    const uint64_t age_ns = static_cast<uint64_t>(reference_now_ns) -
                            static_cast<uint64_t>(in.capture_time_ns);
    return static_cast<double>(age_ns) * vision::kMsPerNs;
  }
  return in.frame_age_ms;
}

Pose2d PropagatePose2dSe2(const Pose2d& p, double delta_x_m, double delta_y_m,
                          double delta_yaw_rad) noexcept {
  if (delta_x_m == 0.0 && delta_y_m == 0.0 && delta_yaw_rad == 0.0) return p;
  const double cy = std::cos(p.yaw_rad);
  const double sy = std::sin(p.yaw_rad);
  return Pose2d{p.x_m + cy * delta_x_m - sy * delta_y_m,
                p.y_m + sy * delta_x_m + cy * delta_y_m,
                WrapAngleRad(p.yaw_rad + delta_yaw_rad)};
}

Pose3d PropagatePose3dSe2(const Pose3d& p, double delta_x_m, double delta_y_m,
                          double delta_yaw_rad) noexcept {
  if (delta_x_m == 0.0 && delta_y_m == 0.0 && delta_yaw_rad == 0.0) return p;
  const gpu_apriltags::SE3 T_i_to_ref{
      gpu_apriltags::exp_so3(gpu_apriltags::Vec3{0.0, 0.0, delta_yaw_rad}),
      gpu_apriltags::Vec3{delta_x_m, delta_y_m, 0.0}};
  return Pose3d::FromSE3(p.ToSE3().compose(T_i_to_ref));
}

// Expresses camera extrinsics at capture time t_i in the robot frame at
// reference time t_ref when the robot displaced by
// T_robot_i_to_ref = {Rz(delta_yaw_rad), (delta_x_m, delta_y_m, 0)} in the t_i
// robot frame:
//   T_field_cam(t_i) = T_field_robot(t_ref) * T_robot_i_to_ref^-1 * T_robot_cam.
gpu_apriltags::SE3 PropagateExtrinsicsForReferenceTime(
    const gpu_apriltags::SE3& T_robot_cam, double delta_x_m, double delta_y_m,
    double delta_yaw_rad) noexcept {
  if (delta_x_m == 0.0 && delta_y_m == 0.0 && delta_yaw_rad == 0.0) {
    return T_robot_cam;
  }
  const gpu_apriltags::SE3 T_robot_i_to_ref{
      gpu_apriltags::exp_so3(gpu_apriltags::Vec3{0.0, 0.0, delta_yaw_rad}),
      gpu_apriltags::Vec3{delta_x_m, delta_y_m, 0.0}};
  return T_robot_i_to_ref.inverse().compose(T_robot_cam);
}

bool IsCameraConfigPairable(const PerCameraFusionInput& in) noexcept {
  return in.enabled && !in.fault_active && in.pre_exclude_reason.empty() &&
         HasValidExtrinsics(in.extrinsics) && in.calibrated_for_resolution;
}

bool IsFrameResultPairable(const PerCameraFusionInput& in,
                           const FrameResult& r,
                           int64_t now_ns,
                           int64_t fresh_ns) noexcept {
  if (!IsCameraConfigPairable(in)) return false;
  if (!r.pose.valid || r.pose.tag_count == 0 ||
      !IsFinitePose2d(r.pose.pose_2d) || !IsFinitePose3d(r.pose.pose_3d) ||
      r.pose_trust == "high_ambiguity" ||
      r.pose_trust == "single_tag_rejected" ||
      r.pose_trust == "uncalibrated" ||
      r.error_message == "invalid_extrinsics" || r.capture_time_ns <= 0) {
    return false;
  }
  if (IsFutureTimestamp(r.capture_time_ns, now_ns)) {
    return false;
  }
  if (now_ns > 0 && now_ns > r.capture_time_ns &&
      (now_ns - r.capture_time_ns) > fresh_ns) {
    return false;
  }
  return true;
}

bool IsLatestInputEligible(const PerCameraFusionInput& in,
                           int64_t now_ns,
                           double stale_threshold_ms) noexcept {
  if (!IsCameraConfigPairable(in)) return false;
  if (in.result.error_message == "invalid_extrinsics") return false;
  if (IsFutureTimestamp(in.capture_time_ns, now_ns)) return false;
  const double eff_age_ms = EffectiveFrameAgeMs(in, now_ns);
  if (!std::isfinite(eff_age_ms) || eff_age_ms > stale_threshold_ms ||
      in.capture_time_ns <= 0) {
    return false;
  }
  if (in.pose_trust == "uncalibrated" || in.pose_trust == "high_ambiguity" ||
      in.pose_trust == "single_tag_rejected") {
    return false;
  }
  return in.result.pose.valid && in.result.pose.tag_count > 0 &&
         IsFinitePose2d(in.result.pose.pose_2d) &&
         IsFinitePose3d(in.result.pose.pose_3d);
}

struct EligibleCamera {
  const PerCameraFusionInput* input{nullptr};
  size_t per_cam_idx{0};
  double delta_x_m{0.0};
  double delta_y_m{0.0};
  double delta_yaw_rad{0.0};
  bool has_gyro_prop{false};
  bool has_xy_prop{false};
  bool has_yaw_prop{false};
  Pose2d prop_pose_2d{};
  Pose3d prop_pose_3d{};
};

struct TimingAndGyroState {
  int64_t min_contrib_ts_ns{0};
  int64_t max_contrib_ts_ns{0};
  int64_t weighted_ts_ns{0};
  double spread_s{0.0};
  double sigma_pos_spread_m{0.0};
  double sigma_yaw_spread_rad{0.0};
  std::optional<double> yaw_ref_rad;
  bool all_gyro_propagated{false};
  bool all_xy_propagated{false};
  bool all_yaw_propagated{false};
};

// Finite upper cap on reused-frame std-dev inflation so observations with valid
// new position info and negligible new visual yaw info stay finite on the wire.
constexpr double kMaxReuseStdDevScale = 1.0e4;

double CameraPositionWeight(
    const PoseEstimateResult& p,
    double single_tag_trust_scale = kSingleTagTrustScale) noexcept {
  const double sx = std::isfinite(p.x_std_m)
                        ? std::max(p.x_std_m, kMinInputXyStdM)
                        : kMinInputXyStdM;
  const double sy = std::isfinite(p.y_std_m)
                        ? std::max(p.y_std_m, kMinInputXyStdM)
                        : kMinInputXyStdM;
  const double trust_scale =
      (p.tag_count >= kMinMultiTagCount)
          ? kMultiTagTrustScale
          : SanitizeSingleTagTrustScale(single_tag_trust_scale);
  return trust_scale / (0.5 * (sx * sx + sy * sy));
}

double CameraYawWeight(
    const PoseEstimateResult& p,
    double single_tag_trust_scale = kSingleTagTrustScale) noexcept {
  // Single-tag IMU-constrained solves strip the shared gyro yaw prior during
  // fusion, so they contribute negligible independent visual yaw information.
  double syaw = std::isfinite(p.yaw_std_rad)
                    ? std::max(p.yaw_std_rad, kMinInputYawStdRad)
                    : kMinInputYawStdRad;
  if (p.used_imu_prior && p.tag_count < kMinMultiTagCount) {
    syaw = std::max(syaw, kImuConstrainedFallbackYawStdRad);
  }
  const double trust_scale =
      (p.tag_count >= kMinMultiTagCount)
          ? kMultiTagTrustScale
          : SanitizeSingleTagTrustScale(single_tag_trust_scale);
  return trust_scale / (syaw * syaw);
}

TimingAndGyroState ComputeTimingAndGyroPropagation(
    std::vector<EligibleCamera>& eligible,
    const GyroHistoryBuffer* gyro_history,
    const ChassisVelocityHistoryBuffer* chassis_velocity) {
  TimingAndGyroState state;
  if (eligible.empty()) return state;

  state.min_contrib_ts_ns = eligible[0].input->capture_time_ns;
  state.max_contrib_ts_ns = eligible[0].input->capture_time_ns;
  for (const auto& e : eligible) {
    state.min_contrib_ts_ns =
        std::min(state.min_contrib_ts_ns, e.input->capture_time_ns);
    state.max_contrib_ts_ns =
        std::max(state.max_contrib_ts_ns, e.input->capture_time_ns);
  }

  double sum_w_ts = 0.0;
  double sum_w_dt = 0.0;
  for (const auto& e : eligible) {
    const double w = CameraPositionWeight(e.input->result.pose,
                                          e.input->single_tag_trust_scale);
    const uint64_t dt_u64 =
        static_cast<uint64_t>(e.input->capture_time_ns) -
        static_cast<uint64_t>(state.min_contrib_ts_ns);
    sum_w_ts += w;
    sum_w_dt += w * static_cast<double>(dt_u64);
  }
  if (sum_w_ts > 0.0) {
    const uint64_t span_u64 =
        static_cast<uint64_t>(state.max_contrib_ts_ns) -
        static_cast<uint64_t>(state.min_contrib_ts_ns);
    const double avg_dt = std::clamp(sum_w_dt / sum_w_ts, 0.0,
                                     static_cast<double>(span_u64));
    const uint64_t off_u64 =
        std::min(span_u64, static_cast<uint64_t>(std::llround(avg_dt)));
    state.weighted_ts_ns =
        state.min_contrib_ts_ns + static_cast<int64_t>(off_u64);
  } else {
    state.weighted_ts_ns = state.max_contrib_ts_ns;
  }

  state.spread_s =
      eligible.size() >= 2
          ? std::max(0.0, static_cast<double>(state.max_contrib_ts_ns -
                                              state.min_contrib_ts_ns) *
                              vision::kSecondsPerNs)
          : 0.0;

  if (gyro_history != nullptr) {
    const auto ref_yaw = gyro_history->InterpolateYaw(state.weighted_ts_ns);
    if (ref_yaw.has_value() && std::isfinite(*ref_yaw)) {
      state.yaw_ref_rad = *ref_yaw;
    }
  }

  bool all_gyro = state.yaw_ref_rad.has_value();
  bool all_xy = (chassis_velocity != nullptr);
  bool all_yaw = true;
  double max_comp_disp_m = 0.0;
  for (auto& e : eligible) {
    e.delta_x_m = 0.0;
    e.delta_y_m = 0.0;
    e.delta_yaw_rad = 0.0;
    e.has_gyro_prop = false;
    e.has_xy_prop = false;
    e.has_yaw_prop = false;

    if (state.yaw_ref_rad.has_value()) {
      if (e.input->capture_time_ns == state.weighted_ts_ns) {
        e.delta_yaw_rad = 0.0;
        e.has_gyro_prop = true;
        e.has_yaw_prop = true;
      } else {
        const auto cam_yaw =
            gyro_history->InterpolateYaw(e.input->capture_time_ns);
        if (cam_yaw.has_value() && std::isfinite(*cam_yaw)) {
          e.delta_yaw_rad = WrapAngleRad(*state.yaw_ref_rad - *cam_yaw);
          e.has_gyro_prop = true;
          e.has_yaw_prop = true;
        } else {
          all_gyro = false;
        }
      }
    }

    if (chassis_velocity != nullptr) {
      if (e.input->capture_time_ns == state.weighted_ts_ns) {
        e.has_xy_prop = true;
        if (!e.has_yaw_prop) {
          e.delta_yaw_rad = 0.0;
          e.has_yaw_prop = true;
        }
      } else {
        const auto disp = chassis_velocity->IntegrateDisplacement(
            e.input->capture_time_ns, state.weighted_ts_ns);
        if (disp.has_value() && std::isfinite(disp->dx_m) &&
            std::isfinite(disp->dy_m) && std::isfinite(disp->dyaw_rad)) {
          e.delta_x_m = disp->dx_m;
          e.delta_y_m = disp->dy_m;
          e.has_xy_prop = true;
          max_comp_disp_m =
              std::max(max_comp_disp_m, std::hypot(e.delta_x_m, e.delta_y_m));
          if (!e.has_gyro_prop) {
            e.delta_yaw_rad = WrapAngleRad(disp->dyaw_rad);
            e.has_yaw_prop = true;
          }
        } else {
          all_xy = false;
        }
      }
    } else {
      all_xy = false;
    }

    if (!e.has_yaw_prop) {
      all_yaw = false;
    }

    e.prop_pose_2d = PropagatePose2dSe2(
        e.input->result.pose.pose_2d, e.delta_x_m, e.delta_y_m, e.delta_yaw_rad);
    e.prop_pose_3d = PropagatePose3dSe2(
        e.input->result.pose.pose_3d, e.delta_x_m, e.delta_y_m, e.delta_yaw_rad);
  }
  state.all_gyro_propagated = all_gyro;
  state.all_xy_propagated = all_xy;
  state.all_yaw_propagated = all_yaw;

  // When ChassisSpeeds XY velocity skew is actively compensated across all
  // contributing cameras, replace the blind worst-case 4.0 m/s inflation with
  // a small residual odometry/wheel-slip modeling uncertainty.
  if (eligible.size() >= 2 && state.all_xy_propagated) {
    state.sigma_pos_spread_m =
        std::hypot(kCompensatedXyDispResidualFraction * max_comp_disp_m,
                   kCompensatedXyResidualVelMps * (state.spread_s * 0.5));
  } else {
    state.sigma_pos_spread_m = kAssumedSpreadVelMps * (state.spread_s * 0.5);
  }

  // When gyro yaw propagation aligned every contributing camera to t_ref,
  // inter-camera heading spread is reduced from blind worst-case robot spin
  // down to gyro drift over half the spread window (or residual chassis omega
  // error when yaw came from ChassisSpeeds without an explicit gyro history).
  double eff_yaw_rate_rad_s = kAssumedSpreadYawRateRadS;
  if (eligible.size() >= 2) {
    if (state.all_gyro_propagated) {
      eff_yaw_rate_rad_s = vision::kDefaultGyroBaselineDriftRadS;
    } else if (state.all_yaw_propagated) {
      eff_yaw_rate_rad_s = kCompensatedChassisYawResidualRateRadS;
    }
  }
  state.sigma_yaw_spread_rad = eff_yaw_rate_rad_s * (state.spread_s * 0.5);
  return state;
}

void BronKerboschMaximalCliques(uint64_t r_mask,
                                uint64_t p_mask,
                                uint64_t x_mask,
                                const std::vector<uint64_t>& adj,
                                std::vector<uint64_t>& cliques) {
  if (cliques.size() >= kMaxEnumeratedCliques) return;
  if (p_mask == 0 && x_mask == 0) {
    if (std::popcount(r_mask) >= kMinConsensusCliqueSize) {
      cliques.push_back(r_mask);
    }
    return;
  }

  // Choose pivot u in (P | X) maximizing |P & N(u)| to minimize branching.
  uint64_t px = p_mask | x_mask;
  int best_deg = -1;
  int pivot = -1;
  while (px != 0) {
    const int u = std::countr_zero(px);
    px &= (px - 1);
    const int deg = std::popcount(p_mask & adj[static_cast<size_t>(u)]);
    if (deg > best_deg) {
      best_deg = deg;
      pivot = u;
    }
  }

  uint64_t candidates =
      (pivot >= 0) ? (p_mask & ~adj[static_cast<size_t>(pivot)]) : p_mask;
  while (candidates != 0) {
    const int v = std::countr_zero(candidates);
    const uint64_t v_bit = uint64_t{1} << v;
    candidates &= ~v_bit;
    BronKerboschMaximalCliques(r_mask | v_bit,
                               p_mask & adj[static_cast<size_t>(v)],
                               x_mask & adj[static_cast<size_t>(v)], adj,
                               cliques);
    p_mask &= ~v_bit;
    x_mask |= v_bit;
  }
}

// Finds a clear agreeing consensus clique of size >= 2 among N >= 3 cameras.
// Prefers largest clique size; fails closed on disjoint equal-size faction
// splits (e.g., 2 cameras vs 2 cameras). Overlapping ties are broken by higher
// total tag count, then higher combined positional precision (lower variance),
// then tighter internal pairwise disagreement.
std::optional<uint64_t> SelectConsensusClique(
    const std::vector<EligibleCamera>& eligible,
    double threshold_m,
    double threshold_deg) {
  const size_t n = eligible.size();
  if (n < kMinCamerasForOutlierConsensus || n > kMaxConsensusBitmaskCameras) {
    return std::nullopt;
  }

  std::vector<uint64_t> adj(n, 0);
  std::vector<double> pair_norm_err(n * n, 0.0);
  const double denom_m = std::max(threshold_m, kMinDisagreementNormFloor);
  const double denom_deg = std::max(threshold_deg, kMinDisagreementNormFloor);

  for (size_t i = 0; i < n; ++i) {
    const auto& pi = eligible[i].prop_pose_2d;
    for (size_t j = i + 1; j < n; ++j) {
      const auto& pj = eligible[j].prop_pose_2d;
      const double dist_m = std::hypot(pi.x_m - pj.x_m, pi.y_m - pj.y_m);
      const double ang_deg =
          std::abs(WrapAngleRad(pi.yaw_rad - pj.yaw_rad)) * vision::kRadToDeg;
      if (dist_m <= threshold_m && ang_deg <= threshold_deg) {
        adj[i] |= (uint64_t{1} << j);
        adj[j] |= (uint64_t{1} << i);
      }
      const double norm = (dist_m / denom_m) + (ang_deg / denom_deg);
      pair_norm_err[i * n + j] = norm;
      pair_norm_err[j * n + i] = norm;
    }
  }

  const uint64_t all_mask =
      (n == kMaxConsensusBitmaskCameras) ? ~uint64_t{0} : ((uint64_t{1} << n) - 1);
  std::vector<uint64_t> cliques;
  BronKerboschMaximalCliques(0, all_mask, 0, adj, cliques);
  if (cliques.empty()) return std::nullopt;

  int max_size = 0;
  for (uint64_t c : cliques) {
    max_size = std::max(max_size, std::popcount(c));
  }
  if (max_size < kMinConsensusCliqueSize) return std::nullopt;

  std::vector<uint64_t> top_cliques;
  for (uint64_t c : cliques) {
    if (std::popcount(c) == max_size) {
      top_cliques.push_back(c);
    }
  }

  // Fail closed when two completely disjoint cliques tie for largest size
  // (e.g., 4 cameras split 2 vs 2 across opposing field locations).
  for (size_t i = 0; i < top_cliques.size(); ++i) {
    for (size_t j = i + 1; j < top_cliques.size(); ++j) {
      if ((top_cliques[i] & top_cliques[j]) == 0) {
        return std::nullopt;
      }
    }
  }

  struct CliqueScore {
    uint64_t mask{0};
    uint64_t total_tags{0};
    double total_precision{0.0};
    double max_internal_norm_err{0.0};
  };

  auto score_clique = [&](uint64_t mask) -> CliqueScore {
    CliqueScore s;
    s.mask = mask;
    std::vector<size_t> members;
    uint64_t m = mask;
    while (m != 0) {
      const size_t idx = static_cast<size_t>(std::countr_zero(m));
      m &= (m - 1);
      members.push_back(idx);
      const auto& p = eligible[idx].input->result.pose;
      s.total_tags += p.tag_count;
      s.total_precision +=
          CameraPositionWeight(p, eligible[idx].input->single_tag_trust_scale);
    }
    for (size_t a = 0; a < members.size(); ++a) {
      for (size_t b = a + 1; b < members.size(); ++b) {
        s.max_internal_norm_err =
            std::max(s.max_internal_norm_err,
                     pair_norm_err[members[a] * n + members[b]]);
      }
    }
    return s;
  };

  CliqueScore best = score_clique(top_cliques[0]);
  for (size_t i = 1; i < top_cliques.size(); ++i) {
    const CliqueScore cand = score_clique(top_cliques[i]);
    if (cand.total_tags != best.total_tags) {
      if (cand.total_tags > best.total_tags) best = cand;
    } else if (cand.total_precision != best.total_precision) {
      if (cand.total_precision > best.total_precision) best = cand;
    } else if (cand.max_internal_norm_err < best.max_internal_norm_err) {
      best = cand;
    }
  }
  return best.mask;
}

struct PoseSanityGateBounds {
  double field_margin_m{vision::kDefaultFieldMarginM};
  double max_robot_z_m{vision::kDefaultMaxRobotZM};
  double max_robot_tilt_rad{vision::kDefaultMaxRobotTiltRad};
  double max_reproj_error_px{vision::kDefaultMaxReprojErrorPx};
  double floor_z_m{vision::kDefaultFloorZM};
  bool check_field_bounds{false};
};

PoseSanityGateBounds AggregateSanityGateBounds(
    const std::vector<const PerCameraFusionInput*>& cams,
    const FieldLayout& layout) noexcept {
  PoseSanityGateBounds b;
  b.check_field_bounds =
      !layout.solver_layout.empty() && layout.length_m > 0.0 &&
      layout.width_m > 0.0;

  if (cams.empty()) return b;

  bool has_margin = false;
  bool has_max_z = false;
  bool has_max_tilt = false;
  bool has_max_reproj = false;
  double sum_floor_z = 0.0;
  size_t floor_z_count = 0;

  for (const auto* in : cams) {
    if (std::isfinite(in->field_margin_m) && in->field_margin_m >= 0.0) {
      b.field_margin_m = has_margin
                             ? std::min(b.field_margin_m, in->field_margin_m)
                             : in->field_margin_m;
      has_margin = true;
    }
    if (std::isfinite(in->max_robot_z_m) && in->max_robot_z_m > 0.0) {
      b.max_robot_z_m = has_max_z
                            ? std::min(b.max_robot_z_m, in->max_robot_z_m)
                            : in->max_robot_z_m;
      has_max_z = true;
    }
    if (std::isfinite(in->max_robot_tilt_rad) && in->max_robot_tilt_rad > 0.0) {
      b.max_robot_tilt_rad =
          has_max_tilt ? std::min(b.max_robot_tilt_rad, in->max_robot_tilt_rad)
                       : in->max_robot_tilt_rad;
      has_max_tilt = true;
    }
    if (std::isfinite(in->max_reproj_error_px) &&
        in->max_reproj_error_px > 0.0) {
      b.max_reproj_error_px =
          has_max_reproj
              ? std::min(b.max_reproj_error_px, in->max_reproj_error_px)
              : in->max_reproj_error_px;
      has_max_reproj = true;
    }
    if (std::isfinite(in->floor_z_m)) {
      sum_floor_z += in->floor_z_m;
      ++floor_z_count;
    }
  }
  if (!has_max_z) b.max_robot_z_m = 0.0;
  if (!has_max_tilt) b.max_robot_tilt_rad = 0.0;
  if (!has_max_reproj) b.max_reproj_error_px = 0.0;
  if (floor_z_count > 0) {
    b.floor_z_m = sum_floor_z / static_cast<double>(floor_z_count);
  }
  return b;
}

bool PassesPoseSanityGates(const gpu_apriltags::SE3& T_field_robot,
                           double reproj_rms_px,
                           bool check_reproj,
                           const FieldLayout& layout,
                           const PoseSanityGateBounds& bounds) noexcept {
  const Pose3d p3 = Pose3d::FromSE3(T_field_robot);
  const Pose2d p2 = p3.ToPose2d();
  if (!IsFinitePose3d(p3) || !IsFinitePose2d(p2) ||
      !std::isfinite(T_field_robot.R[kMat3IdxR22])) {
    return false;
  }
  if (check_reproj) {
    if (!std::isfinite(reproj_rms_px)) return false;
    if (bounds.max_reproj_error_px > 0.0 &&
        reproj_rms_px > bounds.max_reproj_error_px) {
      return false;
    }
  }
  if (bounds.check_field_bounds &&
      !layout.IsPointInsideField(p2.x_m, p2.y_m, bounds.field_margin_m)) {
    return false;
  }
  if (bounds.max_robot_z_m > 0.0 &&
      std::abs(p3.z_m - bounds.floor_z_m) > bounds.max_robot_z_m) {
    return false;
  }
  if (bounds.max_robot_tilt_rad > 0.0) {
    const double cos_tilt =
        std::clamp(T_field_robot.R[kMat3IdxR22], -1.0, 1.0);
    const double tilt_rad = std::acos(cos_tilt);
    if (!std::isfinite(tilt_rad) || tilt_rad > bounds.max_robot_tilt_rad) {
      return false;
    }
  }
  return true;
}

// Extracts visual-only yaw variance (rad^2) from an IMU-constrained posterior
// yaw variance using the Schur complement identity:
//   1 / var_post = I_visual_eff + I_imu_yaw.
// Falls back to kImuConstrainedFallbackYawStdRad^2 when visual yaw information
// is unobservable or non-positive so downstream estimators never double-count
// the robot's gyro.
double ExtractVisualOnlyYawVar(double post_yaw_var_rad2,
                               std::optional<double> imu_yaw_info_rad_inv2,
                               bool force_unobservable) noexcept {
  constexpr double kFallbackVar =
      kImuConstrainedFallbackYawStdRad * kImuConstrainedFallbackYawStdRad;
  if (force_unobservable || !imu_yaw_info_rad_inv2.has_value() ||
      !std::isfinite(post_yaw_var_rad2) ||
      post_yaw_var_rad2 <= kMinPriorVarianceRad2) {
    return kFallbackVar;
  }
  const double total_yaw_info = 1.0 / post_yaw_var_rad2;
  const double visual_yaw_info = total_yaw_info - *imu_yaw_info_rad_inv2;
  if (!std::isfinite(visual_yaw_info) ||
      visual_yaw_info <= kMinVisualYawInfoRadInv2) {
    return kFallbackVar;
  }
  return 1.0 / visual_yaw_info;
}

}  // namespace

double EffectiveSyncSpreadMs(double max_sync_spread_ms, double max_period_ms) {
  if (max_sync_spread_ms <= 0.0) return max_sync_spread_ms;
  if (!std::isfinite(max_period_ms) || max_period_ms <= 0.0) {
    return max_sync_spread_ms;
  }
  const double auto_ceiling_ms = std::max(
      max_sync_spread_ms,
      std::min(kAutoSyncSpreadCapMultiplier * max_sync_spread_ms,
               kMaxAutoSyncSpreadCapMs));
  return std::max(
      max_sync_spread_ms,
      std::min(kSyncSpreadFramePeriodFactor * max_period_ms, auto_ceiling_ms));
}

SynchronizedSelection SelectSynchronizedCameraFrames(
    const std::vector<PerCameraFusionInput>& latest_inputs,
    const std::vector<std::vector<FrameResult>>& per_cam_recent,
    int64_t now_ns,
    double stale_threshold_ms,
    int64_t sync_window_ns) {
  SynchronizedSelection sel;
  sel.inputs = latest_inputs;
  for (auto& in : sel.inputs) {
    if (in.pre_exclude_reason == "timestamp_spread") {
      in.pre_exclude_reason.clear();
    }
  }
  if (sel.inputs.empty() || !std::isfinite(stale_threshold_ms) ||
      stale_threshold_ms < 0.0) {
    return sel;
  }

  const int64_t fresh_ns = static_cast<int64_t>(
      std::llround(stale_threshold_ms * static_cast<double>(vision::kNsPerMs)));

  if (sync_window_ns >= 0) {
    // 1. Determine newest_live_ts across all active pairable-config cameras
    //    (whether their newest frame carries tags or 0 tags) and compute the
    //    tight anchor recency window. Also identify cameras whose newest
    //    received frame is invalid/tagless so we never resurrect an older
    //    tag-bearing frame from a camera that has already moved on to 0 tags.
    int64_t newest_live_ts = 0;
    int64_t max_period_ns = 0;
    std::vector<int64_t> tagless_latest_ts(sel.inputs.size(), 0);
    for (size_t ci = 0; ci < sel.inputs.size(); ++ci) {
      const auto& in = sel.inputs[ci];
      if (!IsCameraConfigPairable(in)) continue;
      if (std::isfinite(in.frame_period_ms) && in.frame_period_ms > 0.0) {
        max_period_ns = std::max(
            max_period_ns,
            static_cast<int64_t>(std::llround(
                in.frame_period_ms * static_cast<double>(vision::kNsPerMs))));
      }
      const bool latest_fresh_non_future =
          in.capture_time_ns > 0 &&
          !IsFutureTimestamp(in.capture_time_ns, now_ns) &&
          (now_ns <= 0 || now_ns <= in.capture_time_ns ||
           (now_ns - in.capture_time_ns) <= fresh_ns);
      if (latest_fresh_non_future) {
        newest_live_ts = std::max(newest_live_ts, in.capture_time_ns);
        if (!IsLatestInputEligible(in, now_ns, stale_threshold_ms)) {
          tagless_latest_ts[ci] = in.capture_time_ns;
        }
      }
      if (ci < per_cam_recent.size()) {
        for (const auto& r : per_cam_recent[ci]) {
          if (r.capture_time_ns > 0 &&
              !IsFutureTimestamp(r.capture_time_ns, now_ns) &&
              (now_ns <= 0 || now_ns <= r.capture_time_ns ||
               (now_ns - r.capture_time_ns) <= fresh_ns)) {
            newest_live_ts = std::max(newest_live_ts, r.capture_time_ns);
          }
        }
      }
    }

    auto is_result_selectable = [&](size_t ci,
                                    const FrameResult& r) noexcept -> bool {
      if (!IsFrameResultPairable(sel.inputs[ci], r, now_ns, fresh_ns)) {
        return false;
      }
      // Do not resurrect an older tag-bearing frame from a camera whose newest
      // received frame is strictly newer and has no valid pose (e.g. 0 tags).
      if (tagless_latest_ts[ci] > 0 &&
          tagless_latest_ts[ci] > r.capture_time_ns) {
        return false;
      }
      return true;
    };

    const int64_t recency_window_ns = std::min(
        kMaxAnchorRecencyWindowNs,
        std::max(sync_window_ns, 2 * max_period_ns));

    std::vector<int64_t> candidate_anchors;
    size_t pairable_camera_count = 0;
    for (size_t ci = 0; ci < sel.inputs.size() && ci < per_cam_recent.size();
         ++ci) {
      bool cam_has_pairable = false;
      for (const auto& r : per_cam_recent[ci]) {
        if (is_result_selectable(ci, r)) {
          // Hard ceiling: never allow an anchor older than
          // kMaxAnchorRecencyWindowNs behind newest_live_ts.
          if (newest_live_ts > 0 &&
              (newest_live_ts - r.capture_time_ns) <=
                  kMaxAnchorRecencyWindowNs) {
            candidate_anchors.push_back(r.capture_time_ns);
          }
          cam_has_pairable = true;
        }
      }
      if (cam_has_pairable) ++pairable_camera_count;
    }

    if (!candidate_anchors.empty() &&
        pairable_camera_count >= kMinPairedCameras) {
      // Sort candidate anchors strictly newest-first. Searching the half-open
      // window [anchor - sync_window_ns, anchor] guarantees every matched set
      // has spread <= sync_window_ns and max_t == anchor, so the first anchor
      // achieving a given match count is strictly the newest valid anchor.
      std::sort(candidate_anchors.rbegin(), candidate_anchors.rend());
      candidate_anchors.erase(
          std::unique(candidate_anchors.begin(), candidate_anchors.end()),
          candidate_anchors.end());

      auto search_anchors = [&](int64_t max_anchor_lag_ns,
                                size_t& out_best_count,
                                int64_t& out_best_anchor) {
        out_best_count = 0;
        out_best_anchor = 0;
        for (int64_t anchor : candidate_anchors) {
          if (newest_live_ts > 0 &&
              (newest_live_ts - anchor) > max_anchor_lag_ns) {
            // candidate_anchors is sorted newest-first, so all remaining
            // anchors are even older.
            break;
          }
          size_t matched = 0;
          for (size_t ci = 0;
               ci < sel.inputs.size() && ci < per_cam_recent.size(); ++ci) {
            bool cam_matched = false;
            for (const auto& r : per_cam_recent[ci]) {
              if (!is_result_selectable(ci, r)) {
                continue;
              }
              if (r.capture_time_ns <= anchor &&
                  (anchor - r.capture_time_ns) <= sync_window_ns) {
                cam_matched = true;
                break;
              }
            }
            if (cam_matched) ++matched;
          }
          if (matched >= kMinPairedCameras && matched > out_best_count) {
            out_best_count = matched;
            out_best_anchor = anchor;
            if (out_best_count == pairable_camera_count) break;
          }
        }
      };

      size_t best_count = 0;
      int64_t best_anchor = 0;
      // Primary pass: restrict anchors to the tight recency window so an older
      // high-camera-count frame can never preempt fresh frames.
      search_anchors(recency_window_ns, best_count, best_anchor);
      // Secondary pass (only when NO multi-camera match exists inside the
      // primary recency window, e.g., one lone fast camera arrived ahead of a
      // synchronized lagging pair): allow up to kMaxAnchorRecencyWindowNs.
      if (best_count < kMinPairedCameras &&
          recency_window_ns < kMaxAnchorRecencyWindowNs) {
        search_anchors(kMaxAnchorRecencyWindowNs, best_count, best_anchor);
      }

      if (best_count >= kMinPairedCameras) {
        sel.matched_count = best_count;
        sel.newest_cap_ns = 0;
        for (size_t ci = 0; ci < sel.inputs.size(); ++ci) {
          const FrameResult* best_r = nullptr;
          if (ci < per_cam_recent.size()) {
            for (const auto& r : per_cam_recent[ci]) {
              if (!is_result_selectable(ci, r)) {
                continue;
              }
              if (r.capture_time_ns <= best_anchor &&
                  (best_anchor - r.capture_time_ns) <= sync_window_ns) {
                if (best_r == nullptr ||
                    r.capture_time_ns > best_r->capture_time_ns) {
                  best_r = &r;
                }
              }
            }
          }
          if (best_r != nullptr) {
            sel.inputs[ci].result = *best_r;
            sel.inputs[ci].capture_time_ns = best_r->capture_time_ns;
            sel.inputs[ci].pose_trust = best_r->pose_trust;
            if (now_ns > 0) {
              sel.inputs[ci].frame_age_ms = std::max(
                  0.0, static_cast<double>(now_ns - best_r->capture_time_ns) *
                           vision::kMsPerNs);
            }
            sel.inputs[ci].pre_exclude_reason.clear();
            sel.newest_cap_ns =
                std::max(sel.newest_cap_ns, best_r->capture_time_ns);
          } else if (IsLatestInputEligible(sel.inputs[ci], now_ns,
                                           stale_threshold_ms)) {
            // Partial match: explicitly exclude unmatched eligible cameras so
            // a newer unmatched frame timestamp cannot override newest_ts_ns
            // inside ComputeMultiCameraFusion().
            sel.inputs[ci].pre_exclude_reason = "timestamp_spread";
          }
        }
        return sel;
      }
    }
  }

  // No synchronized multi-camera match: keep latest_inputs and compute
  // newest_cap_ns strictly across valid/eligible pose cameras.
  sel.matched_count = 0;
  sel.newest_cap_ns = 0;
  for (const auto& in : sel.inputs) {
    if (IsLatestInputEligible(in, now_ns, stale_threshold_ms)) {
      sel.newest_cap_ns = std::max(sel.newest_cap_ns, in.capture_time_ns);
    }
  }
  return sel;
}

FusionSnapshot ComputeMultiCameraFusion(
    const std::vector<PerCameraFusionInput>& inputs,
    const FieldLayout& layout,
    double threshold_m,
    double threshold_deg,
    const gpu_apriltags::ImuPrior* imu_prior,
    double max_fresh_age_ms,
    double max_sync_spread_ms,
    int64_t reference_now_ns,
    const GyroHistoryBuffer* gyro_history,
    const ChassisVelocityHistoryBuffer* chassis_velocity) {
  FusionSnapshot out;
  out.disagreement_threshold_m = threshold_m;
  out.disagreement_threshold_deg = threshold_deg;

  std::vector<EligibleCamera> eligible;
  eligible.reserve(inputs.size());

  for (const auto& in : inputs) {
    const double eff_age_ms = EffectiveFrameAgeMs(in, reference_now_ns);
    const bool ext_valid = HasValidExtrinsics(in.extrinsics) &&
                           in.result.error_message != "invalid_extrinsics";
    const bool pose_finite = IsFinitePose2d(in.result.pose.pose_2d) &&
                             IsFinitePose3d(in.result.pose.pose_3d);
    PerCameraPoseSnapshot snap;
    snap.stable_key = in.stable_key;
    snap.name = in.name;
    snap.valid = in.result.pose.valid && pose_finite && ext_valid;
    snap.pose_2d = in.result.pose.pose_2d;
    snap.pose_3d = in.result.pose.pose_3d;
    snap.tag_count = in.result.pose.tag_count;
    snap.pose_trust = in.pose_trust;
    snap.ambiguity_ratio = in.result.pose.ambiguity_ratio;
    snap.reproj_rms_px = in.result.pose.reproj_rms_px;
    snap.frame_age_ms = eff_age_ms;
    if (in.enabled && !in.fault_active && in.capture_time_ns > 0 &&
        eff_age_ms <= max_fresh_age_ms) {
      for (const auto& tag : in.result.tags) {
        if (tag.valid && layout.FindTag(tag.tag_id)) {
          snap.visible_tag_ids.push_back(tag.tag_id);
        }
      }
    }

    const bool is_quarantined = (in.pre_exclude_reason == "quarantined");
    if (is_quarantined) {
      out.quarantined_cameras.push_back(in.name);
      out.quarantined_camera_keys.push_back(in.stable_key);
    }

    if (!in.enabled) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "disabled";
    } else if (in.fault_active) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "camera_fault";
    } else if (is_quarantined) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "quarantined";
    } else if (!ext_valid) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "invalid_extrinsics";
    } else if (IsFutureTimestamp(in.capture_time_ns, reference_now_ns)) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "future_timestamp";
    } else if (!std::isfinite(eff_age_ms) || !(eff_age_ms <= max_fresh_age_ms) ||
               in.capture_time_ns <= 0) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "stale_frame";
    } else if (!in.calibrated_for_resolution ||
               in.pose_trust == "uncalibrated") {
      snap.included_in_fusion = false;
      snap.exclude_reason = "uncalibrated_resolution";
    } else if (in.pose_trust == "high_ambiguity") {
      snap.included_in_fusion = false;
      snap.exclude_reason = "high_ambiguity";
    } else if (in.pose_trust == "single_tag_rejected") {
      snap.included_in_fusion = false;
      snap.exclude_reason = "single_tag_rejected";
    } else if (!in.result.pose.valid || !pose_finite ||
               in.result.pose.tag_count == 0) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "no_valid_pose";
    } else if (!in.pre_exclude_reason.empty()) {
      snap.included_in_fusion = false;
      snap.exclude_reason = in.pre_exclude_reason;
    } else {
      snap.included_in_fusion = true;
      snap.exclude_reason.clear();
      eligible.push_back(EligibleCamera{&in, out.per_camera_poses.size()});
    }

    out.per_camera_poses.push_back(std::move(snap));
  }

  if (eligible.empty()) {
    return out;
  }

  // Time-align fused camera frames so stale/lagging frames outside the sync
  // window (scaled to the slowest camera's frame period when known) are
  // excluded rather than mixed with newer observations.
  int64_t newest_ts_ns = 0;
  double max_period_ms = 0.0;
  for (const auto& e : eligible) {
    newest_ts_ns = std::max(newest_ts_ns, e.input->capture_time_ns);
    if (std::isfinite(e.input->frame_period_ms) &&
        e.input->frame_period_ms > 0.0) {
      max_period_ms = std::max(max_period_ms, e.input->frame_period_ms);
    }
  }
  const double effective_sync_spread_ms =
      EffectiveSyncSpreadMs(max_sync_spread_ms, max_period_ms);
  if (effective_sync_spread_ms > 0.0 && eligible.size() >= 2) {
    const int64_t max_spread_ns = static_cast<int64_t>(
        std::llround(effective_sync_spread_ms *
                     static_cast<double>(vision::kNsPerMs)));
    std::vector<EligibleCamera> aligned;
    aligned.reserve(eligible.size());
    for (const auto& e : eligible) {
      if (newest_ts_ns - e.input->capture_time_ns > max_spread_ns) {
        out.per_camera_poses[e.per_cam_idx].included_in_fusion = false;
        out.per_camera_poses[e.per_cam_idx].exclude_reason = "timestamp_spread";
      } else {
        aligned.push_back(e);
      }
    }
    eligible = std::move(aligned);
    if (eligible.empty()) {
      return out;
    }
  }

  // Compute reference timestamp and propagate asynchronous camera poses to
  // t_ref using gyro yaw and/or ChassisSpeeds SE(2) displacement when available.
  TimingAndGyroState timing = ComputeTimingAndGyroPropagation(
      eligible, gyro_history, chassis_velocity);

  // Compute pairwise disagreement across all time-aligned eligible cameras
  // using gyro-propagated poses at t_ref.
  for (size_t i = 0; i < eligible.size(); ++i) {
    const auto& pi = eligible[i].prop_pose_2d;
    for (size_t j = i + 1; j < eligible.size(); ++j) {
      const auto& pj = eligible[j].prop_pose_2d;
      const double dist_m = std::hypot(pi.x_m - pj.x_m, pi.y_m - pj.y_m);
      const double ang_deg =
          std::abs(WrapAngleRad(pi.yaw_rad - pj.yaw_rad)) * vision::kRadToDeg;
      if (dist_m > out.max_disagreement_m) out.max_disagreement_m = dist_m;
      if (ang_deg > out.max_disagreement_deg) out.max_disagreement_deg = ang_deg;
    }
  }

  const bool has_disagreement =
      eligible.size() >= 2 &&
      !(out.max_disagreement_m <= threshold_m &&
        out.max_disagreement_deg <= threshold_deg);
  if (has_disagreement) {
    std::optional<uint64_t> consensus_mask;
    if (eligible.size() >= kMinCamerasForOutlierConsensus) {
      consensus_mask =
          SelectConsensusClique(eligible, threshold_m, threshold_deg);
    }

    if (!consensus_mask.has_value()) {
      // Unresolvable disagreement (2-camera disagreement, all-disagree, or
      // disjoint equal-size faction split): fail closed.
      out.disagreement_alert = true;
      for (const auto& e : eligible) {
        out.contributing_cameras.push_back(e.input->name);
        out.contributing_camera_keys.push_back(e.input->stable_key);
      }
      out.timestamp_ns = timing.weighted_ts_ns;
      out.valid = false;
      return out;
    }

    // Consensus clique of size >= 2 resolved the disagreement: exclude only
    // outlier cameras with "pose_outlier" and keep disagreement_alert=false
    // because the contributing cameras agree within threshold (so downstream
    // VisionNt4Consumer accepts the valid consensus pose while diagnostics
    // still observe max_disagreement_m/deg and exclude_reason="pose_outlier").
    std::vector<EligibleCamera> surviving;
    surviving.reserve(eligible.size());
    for (size_t i = 0; i < eligible.size(); ++i) {
      if ((*consensus_mask & (uint64_t{1} << i)) != 0) {
        surviving.push_back(eligible[i]);
      } else {
        out.per_camera_poses[eligible[i].per_cam_idx].included_in_fusion =
            false;
        out.per_camera_poses[eligible[i].per_cam_idx].exclude_reason =
            "pose_outlier";
      }
    }
    eligible = std::move(surviving);
    out.disagreement_alert = false;
    // Recompute timing and motion deltas over only the agreeing consensus clique.
    timing = ComputeTimingAndGyroPropagation(eligible, gyro_history,
                                             chassis_velocity);
  }

  // Track pairwise disagreement across the final contributing cameras (after
  // any consensus outlier exclusion) for honest covariance inflation.
  double contrib_max_disagreement_m = out.max_disagreement_m;
  double contrib_max_disagreement_deg = out.max_disagreement_deg;
  if (has_disagreement) {
    contrib_max_disagreement_m = 0.0;
    contrib_max_disagreement_deg = 0.0;
    for (size_t i = 0; i < eligible.size(); ++i) {
      const auto& pi = eligible[i].prop_pose_2d;
      for (size_t j = i + 1; j < eligible.size(); ++j) {
        const auto& pj = eligible[j].prop_pose_2d;
        const double dist_m = std::hypot(pi.x_m - pj.x_m, pi.y_m - pj.y_m);
        const double ang_deg =
            std::abs(WrapAngleRad(pi.yaw_rad - pj.yaw_rad)) * vision::kRadToDeg;
        if (dist_m > contrib_max_disagreement_m) {
          contrib_max_disagreement_m = dist_m;
        }
        if (ang_deg > contrib_max_disagreement_deg) {
          contrib_max_disagreement_deg = ang_deg;
        }
      }
    }
  }
  const double disagree_xy_floor_m =
      (eligible.size() >= 2 && std::isfinite(contrib_max_disagreement_m) &&
       contrib_max_disagreement_m > 0.0)
          ? (0.5 * contrib_max_disagreement_m)
          : 0.0;
  const double disagree_yaw_floor_rad =
      (eligible.size() >= 2 && std::isfinite(contrib_max_disagreement_deg) &&
       contrib_max_disagreement_deg > 0.0)
          ? (0.5 * contrib_max_disagreement_deg * vision::kDegToRad)
          : 0.0;

  for (const auto& e : eligible) {
    out.contributing_cameras.push_back(e.input->name);
    out.contributing_camera_keys.push_back(e.input->stable_key);
  }
  out.timestamp_ns = timing.weighted_ts_ns;

  const bool used_external_imu_prior =
      imu_prior != nullptr &&
      imu_prior->mode != gpu_apriltags::ImuPriorMode::None;

  // Single contributing camera: enforce post-solve pose sanity gates (Z/tilt/
  // field bounds/reproj), fold mount translation uncertainty in quadrature,
  // apply stddev floors, propagate cov_xy_m2, and strip MegaTag2 IMU yaw prior
  // double-counting when applicable.
  if (eligible.size() == 1) {
    const auto& in = *eligible[0].input;
    const auto& p = in.result.pose;
    const std::vector<const PerCameraFusionInput*> single_cam_inputs{&in};
    const PoseSanityGateBounds gate_bounds =
        AggregateSanityGateBounds(single_cam_inputs, layout);
    if (!PassesPoseSanityGates(p.pose_3d.ToSE3(), p.reproj_rms_px,
                               /*check_reproj=*/true, layout, gate_bounds)) {
      out.valid = false;
      return out;
    }
    const double mt =
        (std::isfinite(in.mount_translation_std_m) &&
         in.mount_translation_std_m >= 0.0)
            ? in.mount_translation_std_m
            : vision::kDefaultMountTranslationStdM;
    const double base_x_std = (std::isfinite(p.x_std_m) && p.x_std_m > 0.0)
                                  ? std::max(p.x_std_m, kMinFusedXyStdM)
                                  : kMinInputXyStdM;
    const double base_y_std = (std::isfinite(p.y_std_m) && p.y_std_m > 0.0)
                                  ? std::max(p.y_std_m, kMinFusedXyStdM)
                                  : kMinInputXyStdM;
    out.valid = true;
    out.pose_2d = p.pose_2d;
    out.pose_3d = p.pose_3d;
    out.x_std_m = std::max(kMinFusedXyStdM, std::hypot(base_x_std, mt));
    out.y_std_m = std::max(kMinFusedXyStdM, std::hypot(base_y_std, mt));
    out.yaw_std_rad = (std::isfinite(p.yaw_std_rad) && p.yaw_std_rad > 0.0)
                          ? std::max(p.yaw_std_rad, kMinFusedYawStdRad)
                          : kMinInputYawStdRad;
    const double raw_cov_xy = p.cov_6x6[kCov6IdxXy];
    if (std::isfinite(raw_cov_xy)) {
      const double max_cov_xy = out.x_std_m * out.y_std_m;
      out.cov_xy_m2 = std::clamp(raw_cov_xy, -max_cov_xy, max_cov_xy);
    } else {
      out.cov_xy_m2 = 0.0;
    }
    if (p.used_imu_prior) {
      const double ma =
          (std::isfinite(in.mount_angle_std_rad) &&
           in.mount_angle_std_rad >= 0.0)
              ? in.mount_angle_std_rad
              : vision::kDefaultMountAngleStdRad;
      const double mount_yaw_var = ma * ma;
      // Prefer the exact IMU yaw Fisher information recorded by AprilTagStage
      // when this frame was solved (preventing negative visual Fisher info if a
      // later gyro sample narrowed the interpolation bracket). Fall back to
      // evaluating the live prior only when older/synthetic callers did not
      // populate `imu_yaw_info_rad_inv2`.
      std::optional<double> imu_yaw_info = p.imu_yaw_info_rad_inv2;
      if (!imu_yaw_info.has_value() && used_external_imu_prior) {
        imu_yaw_info =
            vision::ComputeImuPriorYawInfo(*imu_prior, p.pose_3d.ToSE3());
      }
      const double post_yaw_var = p.cov_6x6[kCov6IdxYawYaw];
      const bool force_unobservable =
          (p.tag_count < kMinMultiTagCount) || !(post_yaw_var > 0.0);
      const double visual_yaw_var = ExtractVisualOnlyYawVar(
          post_yaw_var, imu_yaw_info, force_unobservable);
      out.yaw_std_rad = std::max(
          kMinFusedYawStdRad, std::sqrt(visual_yaw_var + mount_yaw_var));
    }
    return out;
  }

  // Multi-camera joint solve using gpu_apriltags::solve_multi_camera when
  // cameras agree (produces an optimal joint SE(3) estimate with full corner
  // covariance propagation, mount uncertainty, and post-solve sanity gates).
  if (!layout.solver_layout.empty()) {
    struct RigCameraMeta {
      const PerCameraFusionInput* input{nullptr};
      gpu_apriltags::SE3 T_robot_cam_eff{};
      std::vector<std::pair<int32_t, double>> tag_ranges;
    };
    gpu_apriltags::CameraRig rig;
    std::vector<gpu_apriltags::TagObservation> all_obs;
    std::vector<RigCameraMeta> rig_cams;
    std::vector<const PerCameraFusionInput*> rig_cam_inputs;
    rig_cams.reserve(eligible.size());
    rig_cam_inputs.reserve(eligible.size());

    for (const auto& e : eligible) {
      const auto& in = *e.input;
      if (in.camera_model.width <= 0 || in.camera_model.height <= 0 ||
          !HasValidExtrinsics(in.extrinsics)) {
        continue;
      }
      const gpu_apriltags::SE3 T_robot_cam_eff =
          PropagateExtrinsicsForReferenceTime(
              in.extrinsics->ToRobotFromCamera(), e.delta_x_m, e.delta_y_m,
              e.delta_yaw_rad);

      RigCameraMeta meta;
      meta.input = &in;
      meta.T_robot_cam_eff = T_robot_cam_eff;

      const double sys_sigma_px = vision::EffectiveCornerSystematicSigmaPx(
          in.calibration_reproj_error_px);
      const double sys_var_px2 = sys_sigma_px * sys_sigma_px;

      for (const auto& t : in.result.tags) {
        if (!t.valid) continue;
        if (!IsFiniteCorners(t.corners_px)) continue;
        const FieldTag* ftag = layout.FindTag(t.tag_id);
        if (!ftag) continue;
        gpu_apriltags::TagObservation obs;
        obs.tag_id = t.tag_id;
        obs.family_id = 0;
        obs.tag_size_m = ftag->tag_size_m;
        obs.corners = t.corners_px;
        if (t.has_corner_cov && IsValidCornerCov(t.corner_cov)) {
          // Add calibration-RMS-informed lens + field-tag systematic corner
          // variance in quadrature, matching core/backends/apriltag_stage.cc.
          auto cov = t.corner_cov;
          for (auto& c : cov) {
            c[0] += sys_var_px2;
            c[2] += sys_var_px2;
          }
          obs.set_corner_covariances(cov);
        } else {
          obs.set_isotropic_sigma(
              std::max(vision::kDefaultCornerSigmaPx, sys_sigma_px));
        }
        obs.decision_margin = t.decision_margin;
        obs.hamming = t.hamming;
        obs.timestamp_s =
            static_cast<double>(in.capture_time_ns) * vision::kSecondsPerNs;
        obs.camera_id = static_cast<int32_t>(in.camera_id);
        all_obs.push_back(obs);
        meta.tag_ranges.emplace_back(t.tag_id, t.range_m);
      }

      if (!meta.tag_ranges.empty()) {
        rig.add_camera(static_cast<int32_t>(in.camera_id), in.camera_model,
                       T_robot_cam_eff);
        rig_cam_inputs.push_back(&in);
        rig_cams.push_back(std::move(meta));
      }
    }

    if (rig.size() >= 2 && all_obs.size() >= 2) {
      const PoseSanityGateBounds gate_bounds =
          AggregateSanityGateBounds(rig_cam_inputs, layout);

      gpu_apriltags::MultiCameraOptions mopts;
      mopts.max_lm_iters = kMultiCameraMaxLmIters;
      mopts.robust_loss = gpu_apriltags::RobustLoss::Huber;
      mopts.enable_outlier_rejection = true;
      if (used_external_imu_prior) {
        mopts.imu_prior = *imu_prior;
        if (mopts.imu_prior.mode ==
                gpu_apriltags::ImuPriorMode::PlanarFloorHeadingPrior &&
            timing.yaw_ref_rad.has_value()) {
          // Synchronize the heading prior to the exact fusion reference time
          // t_ref that camera extrinsics were propagated to.
          mopts.imu_prior.yaw_rad = *timing.yaw_ref_rad;
          mopts.imu_prior.gyro_history = nullptr;
        }
      } else {
        // Soft planar floor prior for FRC robots when no IMU heading is
        // present.
        mopts.imu_prior = gpu_apriltags::ImuPrior::make_planar_floor_heading(
            kPlanarPriorHeadingYawRad,
            /*sigma_yaw_rad=*/kPlanarPriorSigmaYawRad,
            /*sigma_roll_pitch_rad=*/kPlanarPriorSigmaRollPitchRad,
            /*floor_z_m=*/gate_bounds.floor_z_m,
            /*sigma_z_m=*/kPlanarPriorSigmaZM);
      }
      gpu_apriltags::PoseWithCovariance solved;
      bool imu_prior_applied_to_joint = used_external_imu_prior;
      if (used_external_imu_prior) {
        // Multi-tag visual vs external IMU yaw consistency gate: compute a
        // visual-only joint solve first (preserving floor constraint when
        // using PlanarFloorHeadingPrior) and gate out biased gyro priors when
        // |wrap(visual_yaw - imu_yaw)| > 3 * sqrt(var_vis + var_imu).
        gpu_apriltags::MultiCameraOptions vis_mopts = mopts;
        if (mopts.imu_prior.mode ==
            gpu_apriltags::ImuPriorMode::PlanarFloorHeadingPrior) {
          vis_mopts.imu_prior =
              gpu_apriltags::ImuPrior::make_planar_floor_heading(
                  kPlanarPriorHeadingYawRad,
                  /*sigma_yaw_rad=*/kPlanarPriorSigmaYawRad,
                  /*sigma_roll_pitch_rad=*/mopts.imu_prior.sigma_roll_pitch_rad,
                  /*floor_z_m=*/mopts.imu_prior.floor_z_m,
                  /*sigma_z_m=*/mopts.imu_prior.sigma_z_m);
        } else {
          vis_mopts.imu_prior = gpu_apriltags::ImuPrior{};
        }
        const auto vis_solved = gpu_apriltags::solve_multi_camera(
            all_obs, layout.solver_layout, rig, vis_mopts);
        bool imu_consistent = true;
        if (vis_solved.valid && vis_solved.inlier_tags >= 2) {
          const auto vis_cov3 = vis_solved.position_yaw_covariance();
          double max_mount_angle_rad = 0.0;
          for (const auto* cam_in : rig_cam_inputs) {
            const double ma =
                (std::isfinite(cam_in->mount_angle_std_rad) &&
                 cam_in->mount_angle_std_rad >= 0.0)
                    ? cam_in->mount_angle_std_rad
                    : vision::kDefaultMountAngleStdRad;
            max_mount_angle_rad = std::max(max_mount_angle_rad, ma);
          }
          const double vis_yaw_var =
              std::max(0.0, vis_cov3[kCov3IdxYawYaw]) +
              max_mount_angle_rad * max_mount_angle_rad;
          imu_consistent = vision::IsImuPriorYawConsistent(
              mopts.imu_prior, vis_solved.pose, vis_yaw_var,
              kImuYawConsistencyMaxSigma);
        }
        if (imu_consistent) {
          solved = gpu_apriltags::solve_multi_camera(
              all_obs, layout.solver_layout, rig, mopts);
          imu_prior_applied_to_joint = true;
        } else {
          solved = vis_solved;
          imu_prior_applied_to_joint = false;
        }
      } else {
        solved = gpu_apriltags::solve_multi_camera(
            all_obs, layout.solver_layout, rig, mopts);
      }
      if (solved.valid) {
        const auto cov3 = solved.position_yaw_covariance();
        const bool cov_finite = std::isfinite(cov3[kCov3IdxXx]) &&
                                std::isfinite(cov3[kCov3IdxXy]) &&
                                std::isfinite(cov3[kCov3IdxYy]) &&
                                std::isfinite(cov3[kCov3IdxYawYaw]);
        if (!cov_finite ||
            !PassesPoseSanityGates(solved.pose, solved.reproj_rms_px,
                                   /*check_reproj=*/true, layout,
                                   gate_bounds)) {
          // Fail closed on joint solve sanity-gate violations rather than
          // publishing a garbage pose.
          out.valid = false;
          return out;
        }

        // Propagate per-camera mount translation and angular uncertainty into
        // the joint multi-camera estimate. Weight each independent camera's
        // mount variance by its normalized positional precision weight w_c:
        //   var_combined = sum_c (w_c^2 * var_mount_c), sum_c w_c = 1.
        // This reduces to (1 / K^2) * sum_c var_mount_c for equal-precision
        // cameras while avoiding underestimating mount error when one high-
        // precision camera dominates a distant/single-tag sibling.
        struct MountVarTerm {
          double xy_var{0.0};
          double yaw_var{0.0};
          double raw_weight{0.0};
        };
        std::vector<MountVarTerm> mount_terms;
        mount_terms.reserve(rig_cams.size());
        double sum_pos_weight = 0.0;
        for (const auto& cam_meta : rig_cams) {
          const auto& in = *cam_meta.input;
          const gpu_apriltags::SE3 T_field_cam =
              solved.pose.compose(cam_meta.T_robot_cam_eff);
          double sum_range_m = 0.0;
          size_t range_count = 0;
          for (const auto& [tag_id, det_range_m] : cam_meta.tag_ranges) {
            if (std::isfinite(det_range_m) && det_range_m > 0.0) {
              sum_range_m += det_range_m;
              ++range_count;
            } else if (const FieldTag* ftag = layout.FindTag(tag_id)) {
              const double geom_range_m = gpu_apriltags::vec3_norm(
                  gpu_apriltags::vec3_sub(ftag->T_field_tag_at.t,
                                          T_field_cam.t));
              if (std::isfinite(geom_range_m) && geom_range_m > 0.0) {
                sum_range_m += geom_range_m;
                ++range_count;
              }
            }
          }
          const double mean_range_m =
              (range_count > 0)
                  ? (sum_range_m / static_cast<double>(range_count))
                  : 0.0;
          const double mt =
              (std::isfinite(in.mount_translation_std_m) &&
               in.mount_translation_std_m >= 0.0)
                  ? in.mount_translation_std_m
                  : vision::kDefaultMountTranslationStdM;
          const double ma =
              (std::isfinite(in.mount_angle_std_rad) &&
               in.mount_angle_std_rad >= 0.0)
                  ? in.mount_angle_std_rad
                  : vision::kDefaultMountAngleStdRad;
          MountVarTerm term;
          term.xy_var = mt * mt + (mean_range_m * ma) * (mean_range_m * ma);
          term.yaw_var = ma * ma;
          const double w =
              CameraPositionWeight(in.result.pose, in.single_tag_trust_scale);
          term.raw_weight = (std::isfinite(w) && w > 0.0) ? w : 0.0;
          sum_pos_weight += term.raw_weight;
          mount_terms.push_back(term);
        }
        double combined_mount_xy_var = 0.0;
        double combined_mount_yaw_var = 0.0;
        const double inv_k = 1.0 / static_cast<double>(rig_cams.size());
        const bool use_precision_weights =
            std::isfinite(sum_pos_weight) && sum_pos_weight > 0.0;
        for (const auto& term : mount_terms) {
          const double w_c =
              use_precision_weights ? (term.raw_weight / sum_pos_weight) : inv_k;
          const double w_c2 = w_c * w_c;
          combined_mount_xy_var += w_c2 * term.xy_var;
          combined_mount_yaw_var += w_c2 * term.yaw_var;
        }

        // Prevent MegaTag2 gyro double-counting: strip the external IMU yaw
        // prior information from posterior cov3[8] to recover visual-only yaw
        // variance (only when the external IMU prior was actually applied).
        double visual_yaw_var = std::max(0.0, cov3[kCov3IdxYawYaw]);
        if (imu_prior_applied_to_joint) {
          const auto imu_yaw_info =
              vision::ComputeImuPriorYawInfo(mopts.imu_prior, solved.pose);
          const bool force_unobservable = (solved.inlier_tags <= 1);
          visual_yaw_var = ExtractVisualOnlyYawVar(
              cov3[kCov3IdxYawYaw], imu_yaw_info, force_unobservable);
        }

        const auto p3 = Pose3d::FromSE3(solved.pose);
        const auto p2 = p3.ToPose2d();
        out.valid = true;
        out.pose_3d = p3;
        out.pose_2d = p2;
        out.x_std_m = std::max(
            disagree_xy_floor_m,
            std::hypot(std::max(kMinFusedXyStdM,
                                std::sqrt(std::max(0.0, cov3[kCov3IdxXx]) +
                                          combined_mount_xy_var)),
                       timing.sigma_pos_spread_m));
        out.y_std_m = std::max(
            disagree_xy_floor_m,
            std::hypot(std::max(kMinFusedXyStdM,
                                std::sqrt(std::max(0.0, cov3[kCov3IdxYy]) +
                                          combined_mount_xy_var)),
                       timing.sigma_pos_spread_m));
        out.yaw_std_rad = std::max(
            disagree_yaw_floor_rad,
            std::hypot(
                std::max(kMinFusedYawStdRad,
                         std::sqrt(visual_yaw_var + combined_mount_yaw_var)),
                timing.sigma_yaw_spread_rad));
        const double max_cov_xy = out.x_std_m * out.y_std_m;
        out.cov_xy_m2 =
            std::isfinite(cov3[kCov3IdxXy])
                ? std::clamp(cov3[kCov3IdxXy], -max_cov_xy, max_cov_xy)
                : 0.0;
        return out;
      }
    }
  }

  // Inverse-variance SE(2)/SE(3) weighted fusion fallback using poses
  // propagated to t_ref.
  double sum_wx = 0.0, sum_wy = 0.0, sum_wz = 0.0, sum_wyaw = 0.0;
  double acc_x = 0.0, acc_y = 0.0, acc_z = 0.0;
  double acc_sin = 0.0, acc_cos = 0.0;
  std::vector<const PerCameraFusionInput*> fallback_inputs;
  fallback_inputs.reserve(eligible.size());
  bool all_single_tag_imu = used_external_imu_prior;

  for (const auto& e : eligible) {
    const auto& p = e.input->result.pose;
    fallback_inputs.push_back(e.input);
    if (!p.used_imu_prior || p.tag_count >= kMinMultiTagCount) {
      all_single_tag_imu = false;
    }
    const double sx = std::isfinite(p.x_std_m)
                          ? std::max(p.x_std_m, kMinInputXyStdM)
                          : kMinInputXyStdM;
    const double sy = std::isfinite(p.y_std_m)
                          ? std::max(p.y_std_m, kMinInputXyStdM)
                          : kMinInputXyStdM;
    double syaw = std::isfinite(p.yaw_std_rad)
                      ? std::max(p.yaw_std_rad, kMinInputYawStdRad)
                      : kMinInputYawStdRad;
    if (p.used_imu_prior) {
      // Strip the shared IMU yaw prior per camera before summing inverse
      // variances so mixing multi-tag + single-tag-IMU cameras (or multiple
      // IMU-constrained cameras) never double-counts the robot's gyro.
      const double ma =
          (std::isfinite(e.input->mount_angle_std_rad) &&
           e.input->mount_angle_std_rad >= 0.0)
              ? e.input->mount_angle_std_rad
              : vision::kDefaultMountAngleStdRad;
      const double mount_yaw_var = ma * ma;
      std::optional<double> imu_yaw_info = p.imu_yaw_info_rad_inv2;
      if (!imu_yaw_info.has_value() && used_external_imu_prior) {
        imu_yaw_info =
            vision::ComputeImuPriorYawInfo(*imu_prior, p.pose_3d.ToSE3());
      }
      const double post_yaw_var = p.cov_6x6[kCov6IdxYawYaw];
      const bool force_unobservable =
          (p.tag_count < kMinMultiTagCount) || !(post_yaw_var > 0.0);
      const double visual_yaw_var = ExtractVisualOnlyYawVar(
          post_yaw_var, imu_yaw_info, force_unobservable);
      syaw = std::max(kMinInputYawStdRad,
                      std::sqrt(visual_yaw_var + mount_yaw_var));
    }
    // Scale single-tag camera influence by its configured trust weight.
    const double trust_scale =
        (p.tag_count >= kMinMultiTagCount)
            ? kMultiTagTrustScale
            : SanitizeSingleTagTrustScale(e.input->single_tag_trust_scale);
    const double wx = trust_scale / (sx * sx);
    const double wy = trust_scale / (sy * sy);
    const double wz = wx;
    const double wyaw = trust_scale / (syaw * syaw);

    acc_x += wx * e.prop_pose_2d.x_m;
    acc_y += wy * e.prop_pose_2d.y_m;
    acc_z += wz * e.prop_pose_3d.z_m;
    acc_sin += wyaw * std::sin(e.prop_pose_2d.yaw_rad);
    acc_cos += wyaw * std::cos(e.prop_pose_2d.yaw_rad);

    sum_wx += wx;
    sum_wy += wy;
    sum_wz += wz;
    sum_wyaw += wyaw;
  }

  if (sum_wx > 0.0 && sum_wy > 0.0 && sum_wyaw > 0.0) {
    const double x = acc_x / sum_wx;
    const double y = acc_y / sum_wy;
    const double z = acc_z / sum_wz;
    const double yaw = std::atan2(acc_sin, acc_cos);
    const gpu_apriltags::SE3 T_fallback = MakeFieldRobotPose(x, y, yaw, z);
    const PoseSanityGateBounds gate_bounds =
        AggregateSanityGateBounds(fallback_inputs, layout);
    if (!PassesPoseSanityGates(T_fallback, /*reproj_rms_px=*/0.0,
                               /*check_reproj=*/false, layout, gate_bounds)) {
      out.valid = false;
      return out;
    }
    out.valid = true;
    out.pose_2d = Pose2d{x, y, yaw};
    out.pose_3d = Pose3d::FromSE3(T_fallback);
    out.x_std_m = std::max(
        disagree_xy_floor_m,
        std::hypot(std::max(kMinFusedXyStdM, std::sqrt(1.0 / sum_wx)),
                   timing.sigma_pos_spread_m));
    out.y_std_m = std::max(
        disagree_xy_floor_m,
        std::hypot(std::max(kMinFusedXyStdM, std::sqrt(1.0 / sum_wy)),
                   timing.sigma_pos_spread_m));
    const double base_yaw_std =
        all_single_tag_imu
            ? kImuConstrainedFallbackYawStdRad
            : std::max(kMinFusedYawStdRad, std::sqrt(1.0 / sum_wyaw));
    out.yaw_std_rad = std::max(
        disagree_yaw_floor_rad,
        std::hypot(base_yaw_std, timing.sigma_yaw_spread_rad));
  }
  return out;
}

std::optional<FusedStdDevScales> FusedFrameReuseTracker::StdDevScales(
    const std::vector<PerCameraFusionInput>& inputs,
    const FusionSnapshot& fused) const {
  double total_pos_weight = 0.0;
  double new_pos_weight = 0.0;
  double total_yaw_weight = 0.0;
  double new_yaw_weight = 0.0;
  const size_t n = std::min(inputs.size(), fused.per_camera_poses.size());
  for (size_t i = 0; i < n; ++i) {
    if (!fused.per_camera_poses[i].included_in_fusion) continue;
    const double w_pos = CameraPositionWeight(inputs[i].result.pose,
                                              inputs[i].single_tag_trust_scale);
    const double w_yaw = CameraYawWeight(inputs[i].result.pose,
                                         inputs[i].single_tag_trust_scale);
    total_pos_weight += w_pos;
    total_yaw_weight += w_yaw;
    const auto it = last_published_capture_ns_.find(inputs[i].stable_key);
    if (it == last_published_capture_ns_.end() ||
        inputs[i].capture_time_ns > it->second) {
      new_pos_weight += w_pos;
      new_yaw_weight += w_yaw;
    }
  }
  if (!(new_pos_weight > 0.0) || !std::isfinite(total_pos_weight)) {
    return std::nullopt;
  }
  const double pos_scale = std::clamp(
      std::sqrt(total_pos_weight / new_pos_weight), 1.0, kMaxReuseStdDevScale);
  double yaw_scale = pos_scale;
  if (std::isfinite(total_yaw_weight) && total_yaw_weight > 0.0) {
    yaw_scale = (new_yaw_weight > 0.0)
                    ? std::clamp(std::sqrt(total_yaw_weight / new_yaw_weight),
                                 1.0, kMaxReuseStdDevScale)
                    : kMaxReuseStdDevScale;
  }
  return FusedStdDevScales{pos_scale, yaw_scale};
}

void FusedFrameReuseTracker::MarkPublished(
    const std::vector<PerCameraFusionInput>& inputs,
    const FusionSnapshot& fused) {
  // Consumers drop non-advancing observations, so their frames stay unspent.
  if (!fused.valid || fused.timestamp_ns <= last_published_timestamp_ns_) {
    return;
  }
  last_published_timestamp_ns_ = fused.timestamp_ns;
  const size_t n = std::min(inputs.size(), fused.per_camera_poses.size());
  for (size_t i = 0; i < n; ++i) {
    if (!fused.per_camera_poses[i].included_in_fusion) continue;
    int64_t& last = last_published_capture_ns_[inputs[i].stable_key];
    last = std::max(last, inputs[i].capture_time_ns);
  }
}

void FusedFrameReuseTracker::ResetIfClockRewound(int64_t timestamp_ns,
                                                 int64_t max_rewind_ns) {
  if (last_published_timestamp_ns_ - timestamp_ns > max_rewind_ns) {
    Reset();
  }
}

void FusedFrameReuseTracker::Reset() noexcept {
  last_published_timestamp_ns_ = 0;
  last_published_capture_ns_.clear();
}

ClockSyncSnapshot ComputeClockSync(
    const std::vector<PerCameraFusionInput>& inputs,
    bool shared_clock,
    const std::string& clock_domain,
    double max_fresh_age_ms,
    int64_t reference_now_ns,
    double max_sync_spread_ms) {
  ClockSyncSnapshot snap;
  snap.shared_clock = shared_clock;
  snap.clock_domain = clock_domain;

  int64_t min_ns = std::numeric_limits<int64_t>::max();
  int64_t max_ns = std::numeric_limits<int64_t>::min();
  double max_period_ms = 0.0;
  size_t active_count = 0;

  for (const auto& in : inputs) {
    if (!in.enabled || in.fault_active) continue;
    const double eff_age_ms = EffectiveFrameAgeMs(in, reference_now_ns);
    if (in.capture_time_ns <= 0 || !std::isfinite(eff_age_ms) ||
        eff_age_ms > max_fresh_age_ms) {
      continue;
    }
    min_ns = std::min(min_ns, in.capture_time_ns);
    max_ns = std::max(max_ns, in.capture_time_ns);
    if (std::isfinite(in.frame_period_ms) && in.frame_period_ms > 0.0) {
      max_period_ms = std::max(max_period_ms, in.frame_period_ms);
    }
    ++active_count;
  }

  if (active_count >= 2 && max_ns >= min_ns) {
    snap.spread_ms = static_cast<double>(max_ns - min_ns) * vision::kMsPerNs;
  } else {
    snap.spread_ms = 0.0;
  }

  const double effective_sync_spread_ms =
      EffectiveSyncSpreadMs(max_sync_spread_ms, max_period_ms);
  if (!shared_clock) {
    snap.warning = "Cameras do not share a monotonic clock domain";
  } else if (effective_sync_spread_ms > 0.0 &&
             snap.spread_ms > effective_sync_spread_ms) {
    const int64_t rounded_ms = static_cast<int64_t>(std::llround(
        std::clamp(snap.spread_ms, 0.0, kMaxFormattedSpreadMs)));
    snap.warning = "High inter-camera timestamp spread (" +
                   std::to_string(rounded_ms) + " ms)";
  }
  return snap;
}

nlohmann::json ToJson(const FusionSnapshot& f) {
  nlohmann::json per_cam = nlohmann::json::array();
  for (const auto& p : f.per_camera_poses) {
    per_cam.push_back({
        {"stable_key", p.stable_key},
        {"name", p.name},
        {"valid", p.valid},
        {"included_in_fusion", p.included_in_fusion},
        {"exclude_reason", p.exclude_reason.empty()
                               ? nlohmann::json(nullptr)
                               : nlohmann::json(p.exclude_reason)},
        {"pose_2d", Pose2dToJson(p.pose_2d)},
        {"pose_3d", Pose3dToJson(p.pose_3d)},
        {"tag_count", p.tag_count},
        {"visible_tag_ids", p.visible_tag_ids},
        {"pose_trust", p.pose_trust},
        {"ambiguity_ratio", p.ambiguity_ratio},
        {"reproj_rms_px", p.reproj_rms_px},
        {"frame_age_ms", p.frame_age_ms},
    });
  }

  nlohmann::json j = {
      {"valid", f.valid},
      {"timestamp_ns", f.timestamp_ns},
      {"pose_2d", Pose2dToJson(f.pose_2d)},
      {"pose_3d", Pose3dToJson(f.pose_3d)},
      {"x_std_m", f.x_std_m},
      {"y_std_m", f.y_std_m},
      {"yaw_std_rad", f.yaw_std_rad},
      {"cov_xy_m2", f.cov_xy_m2},
      {"contributing_cameras", f.contributing_cameras},
      {"contributing_camera_keys", f.contributing_camera_keys},
      {"quarantined_cameras", f.quarantined_cameras},
      {"quarantined_camera_keys", f.quarantined_camera_keys},
      {"per_camera_poses", std::move(per_cam)},
      {"max_disagreement_m", f.max_disagreement_m},
      {"max_disagreement_deg", f.max_disagreement_deg},
      {"disagreement_threshold_m", f.disagreement_threshold_m},
      {"disagreement_threshold_deg", f.disagreement_threshold_deg},
      {"disagreement_alert", f.disagreement_alert},
      {"fusion_hz", std::isfinite(f.fusion_hz) ? f.fusion_hz : 0.0},
      {"fusion_compute_us",
       std::isfinite(f.fusion_compute_us) ? f.fusion_compute_us : 0.0},
      {"capture_to_fusion_ms",
       std::isfinite(f.capture_to_fusion_ms) ? f.capture_to_fusion_ms : 0.0},
  };
  if (f.truth.has_value()) {
    j["truth"] = Pose2dToJson(*f.truth);
  }
  return j;
}

nlohmann::json ToJson(const ClockSyncSnapshot& c) {
  return {
      {"shared_clock", c.shared_clock},
      {"clock_domain", c.clock_domain},
      {"spread_ms", c.spread_ms},
      {"warning", c.warning.empty() ? nlohmann::json(nullptr)
                                    : nlohmann::json(c.warning)},
  };
}

}  // namespace vision::server
