#include "server/fusion_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

namespace vision::server {
namespace {

// Upper cap and scaling multipliers for automatic slow-camera sync-spread
// widening in EffectiveSyncSpreadMs().
constexpr double kMaxAutoSyncSpreadCapMs = 100.0;
constexpr double kAutoSyncSpreadCapMultiplier = 2.0;
constexpr double kSyncSpreadFramePeriodFactor = 1.5;

// Per-camera pose uncertainty floors and single-tag trust downweighting used
// when weighting timestamps and falling back to inverse-variance SE(2) fusion.
constexpr double kMinInputXyStdM = vision::kDefaultMinXyStdM;
constexpr double kMinInputYawStdRad = vision::kDefaultMinYawStdRad;
constexpr double kMultiTagTrustScale = 1.0;
constexpr double kSingleTagTrustScale = 0.35;
constexpr uint32_t kMinMultiTagCount = 2;

// Worst-case FRC robot sprint speed and angular velocity used to inflate fused
// uncertainty across inter-camera timestamp spread.
constexpr double kAssumedSpreadVelMps = 4.0;
constexpr double kAssumedSpreadYawRateRadS = 4.0;

// Multi-camera joint SE(3) Levenberg-Marquardt solver iteration cap and soft
// planar-floor prior (weak yaw prior so AprilTags govern heading when no IMU
// heading is available, while constraining roll/pitch/Z to the arena floor).
constexpr int kMultiCameraMaxLmIters = 20;
constexpr double kPlanarPriorHeadingYawRad = 0.0;
constexpr double kPlanarPriorSigmaYawRad = 10.0;
constexpr double kPlanarPriorSigmaRollPitchRad = vision::kDefaultFloorTiltStdRad;
constexpr double kPlanarPriorFloorZM = vision::kDefaultFloorZM;
constexpr double kPlanarPriorSigmaZM = vision::kDefaultFloorZStdM;

// Minimum multi-camera fused output uncertainty floors (meters / radians).
constexpr double kMinFusedXyStdM = 0.015;
constexpr double kMinFusedYawStdRad = 0.01;

// Row-major indices into the 3x3 (x, y, yaw) covariance returned by
// gpu_apriltags::MultiCameraPoseResult::position_yaw_covariance().
constexpr size_t kCov3IdxXx = 0;
constexpr size_t kCov3IdxXy = 1;
constexpr size_t kCov3IdxYy = 4;
constexpr size_t kCov3IdxYawYaw = 8;

double WrapAngleRad(double a) noexcept {
  while (a > std::numbers::pi) a -= 2.0 * std::numbers::pi;
  while (a < -std::numbers::pi) a += 2.0 * std::numbers::pi;
  return a;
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

double EffectiveFrameAgeMs(const PerCameraFusionInput& in,
                           int64_t reference_now_ns) noexcept {
  if (reference_now_ns > 0 && in.capture_time_ns > 0) {
    return std::max(0.0, static_cast<double>(reference_now_ns -
                                             in.capture_time_ns) *
                             vision::kMsPerNs);
  }
  return in.frame_age_ms;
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

FusionSnapshot ComputeMultiCameraFusion(
    const std::vector<PerCameraFusionInput>& inputs,
    const FieldLayout& layout,
    double threshold_m,
    double threshold_deg,
    const gpu_apriltags::ImuPrior* imu_prior,
    double max_fresh_age_ms,
    double max_sync_spread_ms,
    int64_t reference_now_ns) {
  FusionSnapshot out;
  out.disagreement_threshold_m = threshold_m;
  out.disagreement_threshold_deg = threshold_deg;

  struct EligibleCamera {
    const PerCameraFusionInput* input;
    size_t per_cam_idx;
  };
  std::vector<EligibleCamera> eligible;
  eligible.reserve(inputs.size());

  for (const auto& in : inputs) {
    const double eff_age_ms = EffectiveFrameAgeMs(in, reference_now_ns);
    const bool ext_valid = HasValidExtrinsics(in.extrinsics) &&
                           in.result.error_message != "invalid_extrinsics";
    PerCameraPoseSnapshot snap;
    snap.stable_key = in.stable_key;
    snap.name = in.name;
    snap.valid = in.result.pose.valid && ext_valid;
    snap.pose_2d = in.result.pose.pose_2d;
    snap.pose_3d = in.result.pose.pose_3d;
    snap.tag_count = in.result.pose.tag_count;
    snap.pose_trust = in.pose_trust;
    snap.ambiguity_ratio = in.result.pose.ambiguity_ratio;
    snap.reproj_rms_px = in.result.pose.reproj_rms_px;
    snap.frame_age_ms = eff_age_ms;

    if (!in.enabled) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "disabled";
    } else if (in.fault_active) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "camera_fault";
    } else if (!ext_valid) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "invalid_extrinsics";
    } else if (eff_age_ms > max_fresh_age_ms || in.capture_time_ns <= 0) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "stale_frame";
    } else if (!in.calibrated_for_resolution ||
               in.pose_trust == "uncalibrated") {
      snap.included_in_fusion = false;
      snap.exclude_reason = "uncalibrated_resolution";
    } else if (in.pose_trust == "high_ambiguity") {
      snap.included_in_fusion = false;
      snap.exclude_reason = "high_ambiguity";
    } else if (!in.result.pose.valid || in.result.pose.tag_count == 0) {
      snap.included_in_fusion = false;
      snap.exclude_reason = "no_valid_pose";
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

  int64_t min_contrib_ts_ns = eligible[0].input->capture_time_ns;
  int64_t max_contrib_ts_ns = eligible[0].input->capture_time_ns;
  for (const auto& e : eligible) {
    min_contrib_ts_ns = std::min(min_contrib_ts_ns, e.input->capture_time_ns);
    max_contrib_ts_ns = std::max(max_contrib_ts_ns, e.input->capture_time_ns);
  }
  double sum_w_ts = 0.0;
  double sum_w_dt = 0.0;
  for (const auto& e : eligible) {
    const auto& p = e.input->result.pose;
    const double sx = std::max(p.x_std_m, kMinInputXyStdM);
    const double sy = std::max(p.y_std_m, kMinInputXyStdM);
    const double trust_scale = (p.tag_count >= kMinMultiTagCount)
                                   ? kMultiTagTrustScale
                                   : kSingleTagTrustScale;
    const double w = trust_scale / (0.5 * (sx * sx + sy * sy));
    sum_w_ts += w;
    sum_w_dt +=
        w * static_cast<double>(e.input->capture_time_ns - min_contrib_ts_ns);
  }
  const int64_t weighted_ts_ns =
      (sum_w_ts > 0.0)
          ? (min_contrib_ts_ns +
             static_cast<int64_t>(std::llround(sum_w_dt / sum_w_ts)))
          : max_contrib_ts_ns;
  const double spread_s =
      eligible.size() >= 2
          ? std::max(0.0, static_cast<double>(max_contrib_ts_ns -
                                              min_contrib_ts_ns) *
                              vision::kSecondsPerNs)
          : 0.0;
  const double sigma_pos_spread_m = kAssumedSpreadVelMps * (spread_s * 0.5);
  const double sigma_yaw_spread_rad =
      kAssumedSpreadYawRateRadS * (spread_s * 0.5);

  // Compute pairwise disagreement across all time-aligned eligible cameras.
  for (size_t i = 0; i < eligible.size(); ++i) {
    const auto& pi = eligible[i].input->result.pose.pose_2d;
    for (size_t j = i + 1; j < eligible.size(); ++j) {
      const auto& pj = eligible[j].input->result.pose.pose_2d;
      const double dist_m = std::hypot(pi.x_m - pj.x_m, pi.y_m - pj.y_m);
      const double ang_deg =
          std::abs(WrapAngleRad(pi.yaw_rad - pj.yaw_rad)) * vision::kRadToDeg;
      if (dist_m > out.max_disagreement_m) out.max_disagreement_m = dist_m;
      if (ang_deg > out.max_disagreement_deg) out.max_disagreement_deg = ang_deg;
    }
  }
  out.disagreement_alert =
      eligible.size() >= 2 &&
      (out.max_disagreement_m > threshold_m ||
       out.max_disagreement_deg > threshold_deg);

  for (const auto& e : eligible) {
    out.contributing_cameras.push_back(e.input->name);
    out.contributing_camera_keys.push_back(e.input->stable_key);
  }
  out.timestamp_ns = weighted_ts_ns;

  // Never publish an averaged pose of disagreeing cameras as valid=true.
  if (out.disagreement_alert) {
    out.valid = false;
    return out;
  }

  // Single contributing camera: directly adopt its pose.
  if (eligible.size() == 1) {
    const auto& p = eligible[0].input->result.pose;
    out.valid = true;
    out.pose_2d = p.pose_2d;
    out.pose_3d = p.pose_3d;
    out.x_std_m = p.x_std_m;
    out.y_std_m = p.y_std_m;
    out.yaw_std_rad = p.yaw_std_rad;
    return out;
  }

  // Multi-camera joint solve using gpu_apriltags::solve_multi_camera when
  // cameras agree (avoids Huber dropping an entire disagreeing camera while
  // still producing an optimal joint SE(3) estimate in normal operation).
  if (!out.disagreement_alert && !layout.solver_layout.empty()) {
    gpu_apriltags::CameraRig rig;
    std::vector<gpu_apriltags::TagObservation> all_obs;
    for (const auto& e : eligible) {
      const auto& in = *e.input;
      if (in.camera_model.width <= 0 || in.camera_model.height <= 0 ||
          !HasValidExtrinsics(in.extrinsics)) {
        continue;
      }
      rig.add_camera(static_cast<int32_t>(in.camera_id), in.camera_model,
                     in.extrinsics->ToRobotFromCamera());
      for (const auto& t : in.result.tags) {
        if (!t.valid) continue;
        const FieldTag* ftag = layout.FindTag(t.tag_id);
        if (!ftag) continue;
        gpu_apriltags::TagObservation obs;
        obs.tag_id = t.tag_id;
        obs.family_id = 0;
        obs.tag_size_m = ftag->tag_size_m;
        obs.corners = t.corners_px;
        obs.corner_cov = t.corner_cov;
        obs.has_corner_cov = t.has_corner_cov;
        obs.default_corner_sigma_px = vision::kDefaultCornerSigmaPx;
        obs.decision_margin = t.decision_margin;
        obs.hamming = t.hamming;
        obs.timestamp_s =
            static_cast<double>(in.capture_time_ns) * vision::kSecondsPerNs;
        obs.camera_id = static_cast<int32_t>(in.camera_id);
        all_obs.push_back(obs);
      }
    }

    if (rig.size() >= 2 && all_obs.size() >= 2) {
      gpu_apriltags::MultiCameraOptions mopts;
      mopts.max_lm_iters = kMultiCameraMaxLmIters;
      mopts.robust_loss = gpu_apriltags::RobustLoss::Huber;
      mopts.enable_outlier_rejection = true;
      if (imu_prior != nullptr) {
        mopts.imu_prior = *imu_prior;
      } else {
        // Soft planar floor prior for FRC robots when no IMU heading is present.
        mopts.imu_prior = gpu_apriltags::ImuPrior::make_planar_floor_heading(
            kPlanarPriorHeadingYawRad,
            /*sigma_yaw_rad=*/kPlanarPriorSigmaYawRad,
            /*sigma_roll_pitch_rad=*/kPlanarPriorSigmaRollPitchRad,
            /*floor_z_m=*/kPlanarPriorFloorZM,
            /*sigma_z_m=*/kPlanarPriorSigmaZM);
      }
      const auto solved = gpu_apriltags::solve_multi_camera(
          all_obs, layout.solver_layout, rig, mopts);
      if (solved.valid) {
        const auto p3 = Pose3d::FromSE3(solved.pose);
        const auto p2 = p3.ToPose2d();
        if (std::isfinite(p2.x_m) && std::isfinite(p2.y_m) &&
            std::isfinite(p2.yaw_rad)) {
          const auto cov3 = solved.position_yaw_covariance();
          out.valid = true;
          out.pose_3d = p3;
          out.pose_2d = p2;
          out.x_std_m = std::hypot(
              std::max(kMinFusedXyStdM,
                       std::sqrt(std::max(0.0, cov3[kCov3IdxXx]))),
              sigma_pos_spread_m);
          out.y_std_m = std::hypot(
              std::max(kMinFusedXyStdM,
                       std::sqrt(std::max(0.0, cov3[kCov3IdxYy]))),
              sigma_pos_spread_m);
          out.yaw_std_rad = std::hypot(
              std::max(kMinFusedYawStdRad,
                       std::sqrt(std::max(0.0, cov3[kCov3IdxYawYaw]))),
              sigma_yaw_spread_rad);
          out.cov_xy_m2 = cov3[kCov3IdxXy];
          return out;
        }
      }
    }
  }

  // Inverse-variance SE(2)/SE(3) weighted fusion fallback (also used when
  // disagreement_alert is active so the fused pose remains bounded and smooth).
  double sum_wx = 0.0, sum_wy = 0.0, sum_wz = 0.0, sum_wyaw = 0.0;
  double acc_x = 0.0, acc_y = 0.0, acc_z = 0.0;
  double acc_sin = 0.0, acc_cos = 0.0;

  for (const auto& e : eligible) {
    const auto& p = e.input->result.pose;
    const double sx = std::max(p.x_std_m, kMinInputXyStdM);
    const double sy = std::max(p.y_std_m, kMinInputXyStdM);
    const double syaw = std::max(p.yaw_std_rad, kMinInputYawStdRad);
    // Slightly downweight single-tag relative to multi-tag
    const double trust_scale = (p.tag_count >= kMinMultiTagCount)
                                   ? kMultiTagTrustScale
                                   : kSingleTagTrustScale;
    const double wx = trust_scale / (sx * sx);
    const double wy = trust_scale / (sy * sy);
    const double wz = wx;
    const double wyaw = trust_scale / (syaw * syaw);

    acc_x += wx * p.pose_2d.x_m;
    acc_y += wy * p.pose_2d.y_m;
    acc_z += wz * p.pose_3d.z_m;
    acc_sin += wyaw * std::sin(p.pose_2d.yaw_rad);
    acc_cos += wyaw * std::cos(p.pose_2d.yaw_rad);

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
    out.valid = true;
    out.pose_2d = Pose2d{x, y, yaw};
    out.pose_3d = Pose3d::FromSE3(MakeFieldRobotPose(x, y, yaw, z));
    out.x_std_m = std::hypot(
        std::max(kMinFusedXyStdM, std::sqrt(1.0 / sum_wx)), sigma_pos_spread_m);
    out.y_std_m = std::hypot(
        std::max(kMinFusedXyStdM, std::sqrt(1.0 / sum_wy)), sigma_pos_spread_m);
    out.yaw_std_rad = std::hypot(
        std::max(kMinFusedYawStdRad, std::sqrt(1.0 / sum_wyaw)),
        sigma_yaw_spread_rad);
  }
  return out;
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
    if (in.capture_time_ns <= 0 || eff_age_ms > max_fresh_age_ms) continue;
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
    snap.warning = "High inter-camera timestamp spread (" +
                   std::to_string(static_cast<int>(std::round(snap.spread_ms))) +
                   " ms)";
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
      {"per_camera_poses", std::move(per_cam)},
      {"max_disagreement_m", f.max_disagreement_m},
      {"max_disagreement_deg", f.max_disagreement_deg},
      {"disagreement_threshold_m", f.disagreement_threshold_m},
      {"disagreement_threshold_deg", f.disagreement_threshold_deg},
      {"disagreement_alert", f.disagreement_alert},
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
