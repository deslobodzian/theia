#include "server/fusion_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/gyro_history.hpp"
#include "core/time.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision::server {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

double RandomAdv(std::mt19937& rng, double lo, double hi) {
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const double p = u01(rng);
  if (p < 0.04) return kNaN;
  if (p < 0.06) return kInf;
  if (p < 0.08) return -kInf;
  if (p < 0.11) return 0.0;
  if (p < 0.14) return 1e9;
  if (p < 0.17) return -1e9;
  std::uniform_real_distribution<double> d(lo, hi);
  return d(rng);
}

bool IsFiniteSnapshot(const FusionSnapshot& s) {
  if (!s.valid) return true;
  if (!std::isfinite(s.pose_2d.x_m) || !std::isfinite(s.pose_2d.y_m) ||
      !std::isfinite(s.pose_2d.yaw_rad)) {
    return false;
  }
  if (!std::isfinite(s.x_std_m) || !std::isfinite(s.y_std_m) ||
      !std::isfinite(s.yaw_std_rad)) {
    return false;
  }
  if (s.x_std_m <= 0.0 || s.y_std_m <= 0.0 || s.yaw_std_rad <= 0.0) {
    return false;
  }
  if (!std::isfinite(s.max_disagreement_m) ||
      !std::isfinite(s.max_disagreement_deg)) {
    return false;
  }
  return true;
}

TEST(FusionEngineFuzzTest,
     RandomizedMultiCameraFusionNeverCrashesOrEmitsNonFiniteOutputs) {
  FieldLayout layout = MakeDefaultDemoFieldLayout();
  std::mt19937 rng{202705687u};
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  const int64_t base_now_ns = 100'000'000'000LL;
  const std::array<std::string, 4> trusts = {
      "multi_tag", "single_tag_imu", "single_tag_low_trust", "none"};

  for (int iter = 0; iter < 1500; ++iter) {
    const int num_cams = static_cast<int>(rng() % 7);  // 0..6 cameras
    std::vector<PerCameraFusionInput> inputs;
    inputs.reserve(static_cast<size_t>(num_cams));

    for (int c = 0; c < num_cams; ++c) {
      PerCameraFusionInput in;
      in.camera_id = c;
      in.stable_key = "cam_" + std::to_string(c);
      in.name = "cam-" + std::to_string(c);
      in.extrinsics = CameraExtrinsics::FromXyzYprDeg(
          0.25 * (c % 2 == 0 ? 1 : -1), 0.20 * (c < 2 ? 1 : -1), 0.45,
          90.0 * c, -10.0, 0.0);

      const bool adv = u01(rng) < 0.35;
      const double raw_age =
          adv ? RandomAdv(rng, -500.0, 5000.0) : (u01(rng) * 90.0);
      const int64_t age_ms =
          std::isfinite(raw_age)
              ? static_cast<int64_t>(std::clamp(raw_age, -10000.0, 10000.0))
              : 10;
      const int64_t cap_ns = base_now_ns - age_ms * vision::kNsPerMs;

      FrameResult r;
      r.success = u01(rng) < 0.9;
      r.capture_time_ns = cap_ns;
      r.pose_trust = trusts[rng() % trusts.size()];
      r.pose.valid = (r.pose_trust != "none") && (u01(rng) < 0.85);
      r.pose.timestamp_ns = cap_ns;
      r.pose.tag_count =
          adv ? static_cast<uint32_t>(rng() % 10) : (1u + (rng() % 4u));
      const double x =
          adv ? RandomAdv(rng, -20.0, 20.0) : (-4.0 + u01(rng) * 0.2);
      const double y =
          adv ? RandomAdv(rng, -10.0, 10.0) : (1.0 + u01(rng) * 0.2);
      const double yaw =
          adv ? RandomAdv(rng, -10.0, 10.0) : (0.5 + u01(rng) * 0.05);
      r.pose.pose_2d = Pose2d{x, y, yaw};
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(yaw)) {
        r.pose.pose_3d = Pose3d::FromSE3(MakeFieldRobotPose(x, y, yaw, 0.0));
      } else {
        r.pose.pose_3d.x_m = x;
        r.pose.pose_3d.y_m = y;
      }
      r.pose.x_std_m = adv ? RandomAdv(rng, -1.0, 50.0) : 0.03;
      r.pose.y_std_m = adv ? RandomAdv(rng, -1.0, 50.0) : 0.03;
      r.pose.yaw_std_rad = adv ? RandomAdv(rng, -1.0, 150.0) : 0.02;
      r.pose.used_imu_prior = u01(rng) < 0.5;
      if (r.pose.used_imu_prior && u01(rng) < 0.7) {
        r.pose.imu_yaw_info_rad_inv2 =
            adv ? RandomAdv(rng, -100.0, 1e6) : 2500.0;
      }
      in.result = std::move(r);
      inputs.push_back(std::move(in));
    }

    gpu_apriltags::ImuPrior imu{};
    const gpu_apriltags::ImuPrior* imu_ptr = nullptr;
    if (u01(rng) < 0.6) {
      const bool adv_imu = u01(rng) < 0.3;
      imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
          adv_imu ? RandomAdv(rng, -10.0, 10.0) : 0.52,
          adv_imu ? RandomAdv(rng, -1.0, 10.0) : 0.02, 0.02, 0.0, 0.03);
      imu_ptr = &imu;
    }

    const FusionSnapshot fused = ComputeMultiCameraFusion(
        inputs, layout, kDefaultFusionDisagreementThresholdM,
        kDefaultFusionDisagreementThresholdDeg, imu_ptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, base_now_ns);
    EXPECT_TRUE(IsFiniteSnapshot(fused))
        << "Non-finite fused snapshot at iter " << iter;
  }
}

TEST(FusionEngineFuzzTest,
     SelectSynchronizedCameraFramesNeverResurrectsStaleOrTaglessCameras) {
  std::mt19937 rng{777777u};
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int64_t now_ns = 50'000'000'000LL;

  for (int iter = 0; iter < 1000; ++iter) {
    const int n = 1 + static_cast<int>(rng() % 6);
    std::vector<PerCameraFusionInput> latest_inputs;
    std::vector<std::vector<FrameResult>> per_cam_recent;
    latest_inputs.reserve(static_cast<size_t>(n));
    per_cam_recent.reserve(static_cast<size_t>(n));
    int64_t newest_live_ts = 0;

    for (int c = 0; c < n; ++c) {
      PerCameraFusionInput in;
      in.camera_id = c;
      in.stable_key = "cam_" + std::to_string(c);
      in.name = "cam-" + std::to_string(c);
      const int frames = 1 + static_cast<int>(rng() % 8);
      int64_t ts = now_ns - 400LL * vision::kNsPerMs;
      std::vector<FrameResult> hist;
      for (int f = 0; f < frames; ++f) {
        ts += static_cast<int64_t>(20 + (rng() % 45)) * vision::kNsPerMs;
        if (ts > now_ns) ts = now_ns;
        FrameResult r;
        r.success = true;
        r.capture_time_ns = ts;
        const bool has_pose = u01(rng) < 0.65;
        r.pose.valid = has_pose;
        r.pose.timestamp_ns = ts;
        r.pose.tag_count = has_pose ? 2u : 0u;
        r.pose_trust = has_pose ? "multi_tag" : "none";
        r.pose.pose_2d = Pose2d{-3.0, 0.5, 0.0};
        r.pose.x_std_m = 0.03;
        r.pose.y_std_m = 0.03;
        r.pose.yaw_std_rad = 0.02;
        hist.push_back(std::move(r));
      }
      in.result = hist.back();
      newest_live_ts = std::max(newest_live_ts, hist.back().capture_time_ns);
      latest_inputs.push_back(std::move(in));
      per_cam_recent.push_back(std::move(hist));
    }

    const int64_t sync_ns = 50LL * vision::kNsPerMs;
    const auto sel = SelectSynchronizedCameraFrames(
        latest_inputs, per_cam_recent, now_ns, vision::kStaleFrameThresholdMs,
        sync_ns);

    ASSERT_EQ(sel.inputs.size(), latest_inputs.size());
    for (size_t i = 0; i < sel.inputs.size(); ++i) {
      const auto& out = sel.inputs[i];
      if (!out.result.pose.valid || !out.pre_exclude_reason.empty()) continue;
      // Never resurrect a camera whose newest received frame is tagless/invalid
      EXPECT_TRUE(latest_inputs[i].result.pose.valid)
          << "Resurrected tagless camera at iter " << iter;
      if (sel.matched_count >= 2) {
        EXPECT_GE(out.result.capture_time_ns,
                  newest_live_ts - 80LL * vision::kNsPerMs - sync_ns)
            << "Selected stale anchor far behind newest_live_ts at iter "
            << iter;
      }
    }
  }
}

TEST(FusionEngineFuzzTest,
     RenderFieldTagsGray8With3dFieldHandlesExtremePosesAndTagCollisions) {
  const FieldLayout layout = MakeDefaultDemoFieldLayout();
  ASSERT_FALSE(layout.tags.empty());
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      320.0, 320.0, 160.0, 120.0, 320, 240);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -10.0, 0.0);

  SyntheticRenderOptions opts;
  opts.render_3d_field = true;

  std::mt19937 rng{314159u};
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<uint8_t> gray;

  for (int i = 0; i < 250; ++i) {
    gpu_apriltags::SE3 T_robot;
    if (i % 5 == 0) {
      // Directly on top of a tag!
      const auto& tag = layout.tags[rng() % layout.tags.size()];
      T_robot = MakeFieldRobotPose(tag.wpi_pose.x_m + (u01(rng) - 0.5) * 0.05,
                                   tag.wpi_pose.y_m + (u01(rng) - 0.5) * 0.05,
                                   (u01(rng) - 0.5) * 2.0 * std::numbers::pi,
                                   (u01(rng) - 0.5) * 0.5);
    } else if (i % 7 == 0) {
      // Far outside field + extreme z
      T_robot = MakeFieldRobotPose((u01(rng) - 0.5) * 100.0,
                                   (u01(rng) - 0.5) * 100.0,
                                   (u01(rng) - 0.5) * 2.0 * std::numbers::pi,
                                   (u01(rng) - 0.5) * 10.0);
    } else {
      // Random in-field pose
      T_robot = MakeFieldRobotPose((u01(rng) - 0.5) * 16.0,
                                   (u01(rng) - 0.5) * 8.0,
                                   (u01(rng) - 0.5) * 2.0 * std::numbers::pi,
                                   0.0);
    }

    const auto rendered =
        RenderFieldTagsGray8(layout, cam, ext, T_robot, gray, opts);
    EXPECT_EQ(gray.size(), static_cast<size_t>(320 * 240));
    for (const auto& gt : rendered) {
      for (const auto& corner : gt.corners_px) {
        EXPECT_TRUE(std::isfinite(corner[0]));
        EXPECT_TRUE(std::isfinite(corner[1]));
      }
    }
  }
}

TEST(FusionEngineFuzzTest, GyroHistoryBufferAdversarialTimestampsNeverCrash) {
  GyroHistoryBuffer buf;
  std::mt19937 rng{88888u};
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  for (int i = 0; i < 1000; ++i) {
    const int64_t ts =
        static_cast<int64_t>(u01(rng) * 1e12) - 500'000'000'000LL;
    const double yaw = RandomAdv(rng, -10.0, 10.0);
    const double rate = RandomAdv(rng, -50.0, 50.0);
    buf.AddSample(ts, yaw, rate);

    const int64_t qts = ts + static_cast<int64_t>((u01(rng) - 0.5) * 1e8);
    if (const auto res = buf.InterpolateYaw(qts); res.has_value()) {
      EXPECT_TRUE(std::isfinite(*res));
    }
  }
}

TEST(FusionEngineFuzzTest, LoadFieldLayoutFromJsonAdversarialPayloadsNeverCrash) {
  const std::vector<std::string> adversarial_jsons = {
      "",
      "{}",
      "[]",
      "null",
      "{not json",
      R"({"tags": "not_an_array", "field": {"length": 16.5, "width": 8.0}})",
      R"({"tags": [], "field": {"length": -5.0, "width": 0.0}})",
      R"({"tags": [{"ID": 1, "pose": {"translation": {"x": 1e308, "y": -1e308, "z": 0}, "rotation": {"quaternion": {"W": 0, "X": 0, "Y": 0, "Z": 0}}}}], "field": {"length": 16.5, "width": 8.0}})",
      R"({"tags": [{"ID": -1, "pose": {"translation": {"x": 1, "y": 2, "z": 1}, "rotation": {"quaternion": {"W": 1, "X": 0, "Y": 0, "Z": 0}}}}, {"ID": 1, "pose": {"translation": {"x": 1, "y": 2, "z": 1}, "rotation": {"quaternion": {"W": 1, "X": 0, "Y": 0, "Z": 0}}}}, {"ID": 1, "pose": {"translation": {"x": 3, "y": 2, "z": 1}, "rotation": {"quaternion": {"W": 1, "X": 0, "Y": 0, "Z": 0}}}}], "field": {"length": 16.5, "width": 8.0}})",
      R"({"tags": [{"ID": 999999999999}], "field": {"length": 16.5, "width": 8.0}})",
      R"({"tags": [null, 123, "bad", {}], "field": null})",
  };

  std::mt19937 rng{13579u};
  for (const auto& payload : adversarial_jsons) {
    FieldLayout out;
    std::string err;
    const bool ok = LoadFieldLayoutFromJson(payload, vision::kFrcAprilTagSizeM,
                                            &out, &err);
    if (ok) {
      EXPECT_TRUE(std::isfinite(out.length_m));
      EXPECT_TRUE(std::isfinite(out.width_m));
      for (const auto& tag : out.tags) {
        EXPECT_TRUE(std::isfinite(tag.wpi_pose.x_m));
        EXPECT_TRUE(std::isfinite(tag.wpi_pose.y_m));
        EXPECT_TRUE(std::isfinite(tag.wpi_pose.z_m));
      }
    }
  }

  // Random byte-mutated JSON fuzzing (200 mutations)
  std::string seed_json =
      R"({"tags":[{"ID":1,"pose":{"translation":{"x":4.0,"y":2.0,"z":1.0},"rotation":{"quaternion":{"W":1.0,"X":0.0,"Y":0.0,"Z":0.0}}}}],"field":{"length":16.54,"width":8.07}})";
  for (int i = 0; i < 200; ++i) {
    std::string mutated = seed_json;
    const int flips = 1 + static_cast<int>(rng() % 8);
    for (int f = 0; f < flips; ++f) {
      mutated[rng() % mutated.size()] = static_cast<char>(rng() % 256);
    }
    FieldLayout out;
    std::string err;
    const bool ok = LoadFieldLayoutFromJson(mutated, vision::kFrcAprilTagSizeM,
                                            &out, &err);
    if (ok) {
      EXPECT_TRUE(std::isfinite(out.length_m));
      EXPECT_TRUE(std::isfinite(out.width_m));
    }
  }
}

}  // namespace
}  // namespace vision::server
