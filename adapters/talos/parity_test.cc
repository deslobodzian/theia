// Pipeline / direct-projection / raster consistency tests for @talos_vision's
// CameraNode against @vision//core's VisionPipeline::ProcessFrame.
//
// Note: this suite verifies internal consistency across CameraNode's direct
// projection (rasterize=false), background raster worker (rasterize=true), and
// VisionPipeline::ProcessFrame. The cross-repo VIS-3 old-vs-new differential
// against 2026-robot's legacy Vision node lives in 2026-robot.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "geometry/geometry_generated.h"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"
#include "vision/vision_generated.h"

namespace talos_vision {
namespace {

using namespace std::chrono_literals;

std::string Runfile(const char* env) {
  std::string error;
  std::unique_ptr<rules_cc::cc::runfiles::Runfiles> runfiles(
      rules_cc::cc::runfiles::Runfiles::CreateForTest(BAZEL_CURRENT_REPOSITORY,
                                                      &error));
  const char* location = std::getenv(env);
  if (!runfiles || location == nullptr) {
    throw std::runtime_error(std::string("runfile unavailable: ") + env + " " +
                             error);
  }
  return runfiles->Rlocation(location);
}

talos::testing::Sim MakeSim(bool rasterize,
                            std::string_view camera_overrides = {},
                            std::string_view node_overrides = {},
                            std::string_view extra_toml = {}) {
  std::ostringstream text;
  text << "include = "
       << std::quoted(
              std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string())
       << "\n[subsystems.front_left_camera]\n"
       << "rasterize = " << (rasterize ? "true" : "false") << '\n'
       << "backend = \"cpu\"\n"
       << "pixel_std_px = 0.33\n"
       << "min_xy_std_m = 0.02\n"
       << "min_yaw_std_rad = 0.035\n"
       << node_overrides << "[subsystems.front_left_camera.camera]\n"
       << "pixel_noise_std = 0.0\n"
       << "sensor_noise_std_gray = 0.0\n"
       << "exposure_gain_std = 0.0\n";
  if (camera_overrides.find("pitch_rad =") == std::string_view::npos) {
    text << "pitch_rad = 0.0\n";
  }
  text << camera_overrides << extra_toml;
  return talos::testing::Sim::FromToml(text.str());
}

struct NodeSample {
  geometry::PoseObservation obs;
  vision::VisionStatus status;
};

NodeSample SampleCameraNode(bool rasterize, geometry::Pose2d pose,
                            std::string_view camera_overrides = {},
                            std::uint64_t step_before_ms = 100,
                            std::uint64_t extra_wait_ms = 60) {
  auto sim = MakeSim(rasterize, camera_overrides);
  auto& cam = sim.add<CameraNode>("front_left_camera");
  sim.step(std::chrono::milliseconds(step_before_ms));
  const geometry::OdometrySample truth{
      static_cast<std::uint64_t>(sim.now().nanos()), pose,
      geometry::Twist2d{0.0, 0.0, 0.0}};
  sim.publish(sim::topics::kState, truth);
  sim.step(10ms);
  if (rasterize) {
    const auto expected_stamp = CameraNode::CorrectCaptureTimestamp(
        truth.sample_time_ns(), cam.latency_offset_ns(),
        cam.sim_timestamp_lag_ns());
    for (int i = 0; i < 1000; ++i) {
      sim.publish(sim::topics::kState, truth);
      sim.step(1ms);
      EXPECT_TRUE(cam.WaitForSimWorker(60s));
      const auto obs =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      if (obs.has_value() && expected_stamp.has_value() &&
          obs->sample_time_ns() == *expected_stamp) {
        break;
      }
    }
  } else if (extra_wait_ms > 0) {
    sim.step(std::chrono::milliseconds(extra_wait_ms));
  }
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  const auto st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  EXPECT_TRUE(obs.has_value());
  EXPECT_TRUE(st.has_value());
  return {obs.value_or(geometry::PoseObservation{}),
          st.value_or(vision::VisionStatus{})};
}

gpu_apriltags::Mat3 Rx(double a) noexcept {
  const double c = std::cos(a), s = std::sin(a);
  return {1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c};
}
gpu_apriltags::Mat3 Ry(double a) noexcept {
  const double c = std::cos(a), s = std::sin(a);
  return {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
}
gpu_apriltags::Mat3 Rz(double a) noexcept {
  const double c = std::cos(a), s = std::sin(a);
  return {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
}

gpu_apriltags::SE3 PerturbMountNwu(const vision::CameraExtrinsics& believed,
                                   double dx, double dy, double dz,
                                   double droll, double dpitch, double dyaw) {
  constexpr gpu_apriltags::Mat3 kR_nwu_opt = {0.0, 0.0, 1.0,  -1.0, 0.0,
                                              0.0, 0.0, -1.0, 0.0};
  gpu_apriltags::SE3 T_opt_to_nwu;
  T_opt_to_nwu.R = gpu_apriltags::mat3_transpose(kR_nwu_opt);
  gpu_apriltags::SE3 T_delta;
  T_delta.R = gpu_apriltags::mat3_mul(
      Rz(dyaw), gpu_apriltags::mat3_mul(Ry(dpitch), Rx(droll)));
  T_delta.t = {dx, dy, dz};
  gpu_apriltags::SE3 T_nwu_to_opt;
  T_nwu_to_opt.R = kR_nwu_opt;
  return believed.ToRobotFromCamera()
      .compose(T_opt_to_nwu)
      .compose(T_delta)
      .compose(T_nwu_to_opt);
}

vision::FrameResult RunReferencePipeline(
    const vision::PipelineConfig& cfg,
    const gpu_apriltags::SE3& T_field_robot_true,
    const gpu_apriltags::SE3& T_robot_cam_actual,
    std::optional<std::uint64_t> visible_tag_mask = std::nullopt) {
  const auto T_robot_cam_believed = cfg.extrinsics.value().ToRobotFromCamera();
  const auto T_sim_robot = T_field_robot_true.compose(T_robot_cam_actual)
                               .compose(T_robot_cam_believed.inverse());

  std::vector<std::uint8_t> pixels;
  vision::SyntheticRenderOptions opts;
  opts.noise_sigma = 0.0;
  opts.min_range_m = 0.1;
  opts.max_range_m = std::max(15.0, cfg.max_tag_range_m);
  opts.min_facing_cos = 0.2;
  opts.min_tag_edge_px = 4.0;
  opts.visible_tag_mask = visible_tag_mask;
  vision::RenderFieldTagsGray8(cfg.layout, cfg.camera_model,
                               cfg.extrinsics.value(), T_sim_robot, pixels,
                               opts);

  vision::FrameMetadata meta;
  meta.camera_id = cfg.camera_id;
  meta.sequence_number = 1;
  meta.capture_time_ns = 100'000'000LL;
  meta.width = static_cast<std::uint32_t>(cfg.camera_model.width);
  meta.height = static_cast<std::uint32_t>(cfg.camera_model.height);
  meta.stride = meta.width;
  meta.format = vision::PixelFormat::kGray8;
  meta.timestamp_kind = vision::TimestampKind::kExposure;

  vision::VisionPipeline pipeline(cfg);
  return pipeline.ProcessFrame(
      vision::Frame::Borrowed(meta, pixels.data(), pixels.size()));
}

vision::FrameResult RunReferencePipeline(
    const vision::PipelineConfig& cfg, geometry::Pose2d pose,
    const gpu_apriltags::SE3& T_robot_cam_actual) {
  return RunReferencePipeline(
      cfg, vision::MakeFieldRobotPose(pose.x_m(), pose.y_m(), pose.yaw_rad()),
      T_robot_cam_actual);
}

struct CameraObserver {
  struct Frame {
    geometry::PoseObservation obs;
    std::uint64_t delivery_ns;
  };
  explicit CameraObserver(talos::Node& n)
      : node(n),
        state(n.subscribe<geometry::PoseObservation>(
            "/front_left_camera/state",
            [this](const geometry::PoseObservation& o) {
              frames.push_back(
                  {o, static_cast<std::uint64_t>(node.now().nanos())});
            })) {}
  talos::Node& node;
  std::vector<Frame> frames;
  talos::Subscription<geometry::PoseObservation> state;
};

TEST(VisionConsistencyTest, RasterCameraNodeMatchesVisionPipelineExactly) {
  auto cfg_sim = MakeSim(/*rasterize=*/true);
  auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
  const auto pcfg = cfg_cam.pipeline_config();

  for (const auto& pose :
       {geometry::Pose2d{2.7, 4.0, 0.05}, geometry::Pose2d{3.2, 3.6, -0.08}}) {
    const auto ref =
        RunReferencePipeline(pcfg, pose,
                     pcfg.extrinsics.value().ToRobotFromCamera());
    ASSERT_TRUE(ref.pose.valid);
    ASSERT_GE(ref.pose.tag_count, 2u);

    const auto node = SampleCameraNode(/*rasterize=*/true, pose);
    ASSERT_TRUE(node.obs.valid());
    EXPECT_EQ(node.obs.tag_count(), ref.pose.tag_count);
    EXPECT_DOUBLE_EQ(node.obs.pose().x_m(), ref.pose.pose_2d.x_m);
    EXPECT_DOUBLE_EQ(node.obs.pose().y_m(), ref.pose.pose_2d.y_m);
    EXPECT_DOUBLE_EQ(node.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad);
    EXPECT_DOUBLE_EQ(node.obs.x_std_m(), ref.pose.x_std_m);
    EXPECT_DOUBLE_EQ(node.obs.y_std_m(), ref.pose.y_std_m);
    EXPECT_DOUBLE_EQ(node.obs.yaw_std_rad(), ref.pose.yaw_std_rad);
    EXPECT_EQ(node.status.visible_tag_count(), ref.pose.tag_count);
  }
}

TEST(VisionConsistencyTest,
     DirectProjectionMatchesVisionPipelineAndRangeRejection) {
  const geometry::Pose2d pose{2.7, 4.0, 0.04};
  auto cfg_sim = MakeSim(/*rasterize=*/false);
  auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
  const auto pcfg = cfg_cam.pipeline_config();

  const auto ref =
      RunReferencePipeline(pcfg, pose,
                     pcfg.extrinsics.value().ToRobotFromCamera());
  ASSERT_TRUE(ref.pose.valid);

  const auto direct = SampleCameraNode(/*rasterize=*/false, pose);
  ASSERT_TRUE(direct.obs.valid());
  EXPECT_EQ(direct.obs.tag_count(), ref.pose.tag_count);
  EXPECT_NEAR(direct.obs.pose().x_m(), ref.pose.pose_2d.x_m, 0.03);
  EXPECT_NEAR(direct.obs.pose().y_m(), ref.pose.pose_2d.y_m, 0.03);
  EXPECT_NEAR(direct.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad, 0.02);
  EXPECT_GE(direct.obs.x_std_m(), 0.02);
  EXPECT_GE(direct.obs.y_std_m(), 0.02);
  EXPECT_GE(direct.obs.yaw_std_rad(), 0.035);
  EXPECT_NEAR(direct.obs.x_std_m(), ref.pose.x_std_m, 0.05);
  EXPECT_NEAR(direct.obs.y_std_m(), ref.pose.y_std_m, 0.05);
  EXPECT_NEAR(direct.obs.yaw_std_rad(), ref.pose.yaw_std_rad, 0.02);

  auto tight_cfg = pcfg;
  tight_cfg.max_tag_range_m = 1.0;
  const auto ref_rej = RunReferencePipeline(
      tight_cfg, pose, tight_cfg.extrinsics.value().ToRobotFromCamera());
  EXPECT_FALSE(ref_rej.pose.valid);
  std::uint32_t ref_range_rejected = 0;
  for (const auto& t : ref_rej.tags) {
    if (!t.valid && t.reject_reason == "range") ++ref_range_rejected;
  }
  ASSERT_GE(ref_range_rejected, 2u);

  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    const auto rej = SampleCameraNode(rasterize, pose, "max_range_m = 1.0\n");
    EXPECT_FALSE(rej.obs.valid());
    EXPECT_EQ(rej.status.visible_tag_count(), 0u);
    EXPECT_EQ(rej.status.range_rejected_count(), ref_range_rejected);
  }
}

TEST(
    VisionConsistencyTest,
    SixDofMountPerturbationsAndNonZeroPitchMatchAcrossDirectRasterAndPipeline) {
  const geometry::Pose2d pose{2.7, 4.0, 0.0};
  struct PerturbCase {
    const char* name;
    double pitch_rad;
    double dx, dy, dz;
    double droll, dpitch, dyaw;
  };
  const std::vector<PerturbCase> cases = {
      {"planar_xy_yaw_pitch0", 0.0, 0.06, -0.04, 0.0, 0.0, 0.0, 0.025},
      {"nonzero_pitch_nominal", -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      {"z_and_pitch_error_with_nonzero_pitch", -0.10, 0.0, 0.0, 0.06, 0.0,
       0.025, 0.0},
      {"roll_error_with_nonzero_pitch", -0.10, 0.0, 0.0, 0.0, 0.035, 0.0, 0.0},
      {"combined_6dof", -0.10, 0.04, -0.03, 0.05, 0.02, -0.02, 0.02},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    std::ostringstream overrides;
    overrides << "pitch_rad = " << c.pitch_rad << '\n'
              << "sim_mount_error_x_m = " << c.dx << '\n'
              << "sim_mount_error_y_m = " << c.dy << '\n'
              << "sim_mount_error_z_m = " << c.dz << '\n'
              << "sim_mount_error_roll_rad = " << c.droll << '\n'
              << "sim_mount_error_pitch_rad = " << c.dpitch << '\n'
              << "sim_mount_error_yaw_rad = " << c.dyaw << '\n';

    const auto direct =
        SampleCameraNode(/*rasterize=*/false, pose, overrides.str());
    const auto raster =
        SampleCameraNode(/*rasterize=*/true, pose, overrides.str());
    ASSERT_TRUE(direct.obs.valid());
    ASSERT_TRUE(raster.obs.valid());

    auto cfg_sim = MakeSim(/*rasterize=*/true,
                           "pitch_rad = " + std::to_string(c.pitch_rad) + "\n");
    auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
    const auto pcfg = cfg_cam.pipeline_config();
    const auto T_actual = PerturbMountNwu(pcfg.extrinsics.value(), c.dx, c.dy,
                                          c.dz, c.droll, c.dpitch, c.dyaw);
    const auto ref = RunReferencePipeline(pcfg, pose, T_actual);
    ASSERT_TRUE(ref.pose.valid);

    // Raster CameraNode and VisionPipeline match bit-for-bit.
    EXPECT_DOUBLE_EQ(raster.obs.pose().x_m(), ref.pose.pose_2d.x_m);
    EXPECT_DOUBLE_EQ(raster.obs.pose().y_m(), ref.pose.pose_2d.y_m);
    EXPECT_DOUBLE_EQ(raster.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad);

    // Direct projection matches VisionPipeline within pixel-quantization tol.
    EXPECT_NEAR(direct.obs.pose().x_m(), ref.pose.pose_2d.x_m, 0.03);
    EXPECT_NEAR(direct.obs.pose().y_m(), ref.pose.pose_2d.y_m, 0.03);
    EXPECT_NEAR(direct.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad, 0.015);
  }
}

TEST(VisionConsistencyTest, LagAndLatencyOffsetParityAcrossDirectAndRaster) {
  const geometry::Pose2d pose{2.7, 4.0, 0.02};
  const std::string overrides =
      "sim_timestamp_lag_us = 30000\nlatency_offset_us = 10000\n";

  const auto direct = SampleCameraNode(/*rasterize=*/false, pose, overrides);
  const auto raster = SampleCameraNode(/*rasterize=*/true, pose, overrides);
  ASSERT_TRUE(direct.obs.valid());
  ASSERT_TRUE(raster.obs.valid());

  EXPECT_EQ(direct.obs.sample_time_ns(), 120'000'000ULL);
  EXPECT_EQ(raster.obs.sample_time_ns(), 120'000'000ULL);
  EXPECT_NEAR(direct.obs.pose().x_m(), raster.obs.pose().x_m(), 0.03);
  EXPECT_NEAR(direct.obs.pose().y_m(), raster.obs.pose().y_m(), 0.03);
  EXPECT_NEAR(direct.obs.pose().yaw_rad(), raster.obs.pose().yaw_rad(), 0.015);
}

// Moving-pose FIFO lag queue test: under sim_timestamp_lag_us = 40 ms with the
// robot translating along X, each delivered observation must carry the earlier
// capture pose corresponding to its sample_time_ns() (not the robot's pose at
// delivery), in capture order, matching across direct and raster modes.
TEST(VisionConsistencyTest,
     MovingPoseLagQueuePreservesEarlierPoseAcrossDirectAndRaster) {
  auto collect = [](bool rasterize) {
    auto sim = MakeSim(
        rasterize,
        "fps = 25\nsim_timestamp_lag_us = 40000\nlatency_offset_us = 40000\n",
        "period_us = 10000\n",
        "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 10000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");
    auto& obs = sim.add<CameraObserver>("observer");

    // Step 20 ticks (0..190 ms) moving +0.02 m per 10 ms (2 m/s along +X).
    // At 25 fps (40 ms period), captures occur at 0, 40, 80, 120, 160 ms
    // with true X = 2.50, 2.58, 2.66, 2.74, 2.82 m, delivered 40 ms later.
    geometry::OdometrySample last_truth{};
    for (int step = 0; step < 20; ++step) {
      const double x = 2.50 + step * 0.02;
      last_truth = geometry::OdometrySample{
          static_cast<std::uint64_t>(sim.now().nanos()),
          geometry::Pose2d{x, 4.0, 0.0}, geometry::Twist2d{2.0, 0.0, 0.0}};
      sim.publish(sim::topics::kState, last_truth);
      sim.step(10ms);
      if (rasterize) {
        EXPECT_TRUE(cam.WaitForSimWorker(60s));
      }
    }
    // Keep last truth fresh for 60 ms so all in-flight lagged frames drain.
    for (int step = 0; step < 6; ++step) {
      sim.publish(sim::topics::kState, last_truth);
      sim.step(10ms);
      if (rasterize) {
        EXPECT_TRUE(cam.WaitForSimWorker(60s));
      }
    }
    return obs.frames;
  };

  const auto direct_frames = collect(/*rasterize=*/false);
  const auto raster_frames = collect(/*rasterize=*/true);

  ASSERT_EQ(direct_frames.size(), 5u);
  ASSERT_EQ(raster_frames.size(), 5u);

  for (std::size_t i = 0; i < direct_frames.size(); ++i) {
    SCOPED_TRACE(i);
    const std::uint64_t expected_capture_ns = i * 40'000'000ULL;
    const double expected_x = 2.50 + static_cast<double>(i) * 0.08;

    EXPECT_TRUE(direct_frames[i].obs.valid());
    EXPECT_TRUE(raster_frames[i].obs.valid());
    EXPECT_EQ(direct_frames[i].obs.sample_time_ns(), expected_capture_ns);
    EXPECT_EQ(raster_frames[i].obs.sample_time_ns(), expected_capture_ns);
    EXPECT_GE(direct_frames[i].delivery_ns,
              expected_capture_ns + 40'000'000ULL);
    EXPECT_GE(raster_frames[i].delivery_ns,
              expected_capture_ns + 40'000'000ULL);
    EXPECT_NEAR(direct_frames[i].obs.pose().x_m(), expected_x, 0.02);
    EXPECT_NEAR(raster_frames[i].obs.pose().x_m(), expected_x, 0.05);
    EXPECT_NEAR(direct_frames[i].obs.pose().x_m(),
                raster_frames[i].obs.pose().x_m(), 0.04);
  }
}

// REQ-DEV-54: 6-DoF chassis pose (/sim/state/chassis) and per-camera tag
// occlusion (/sim/state/vision) agree across SimulateDirect, SimulateRaster,
// and VisionPipeline::ProcessFrame, including 3D pose recovery and FOV
// clipping from pitch/roll/z.
TEST(VisionConsistencyTest,
     SixDofChassisAndOcclusionMatchAcrossDirectRasterAndPipeline) {
  auto fnv1a = [](std::string_view text) {
    std::uint32_t h = 2166136261u;
    for (const char c : text) {
      h ^= static_cast<unsigned char>(c);
      h *= 16777619u;
    }
    return h;
  };
  auto make_se3 = [](double x, double y, double z, double roll, double pitch,
                     double yaw) {
    gpu_apriltags::SE3 T;
    T.R = gpu_apriltags::mat3_mul(Rz(yaw),
                                  gpu_apriltags::mat3_mul(Ry(pitch), Rx(roll)));
    T.t = {x, y, z};
    return T;
  };
  auto sample_6dof = [&](bool rasterize, double x, double y, double z,
                         double roll, double pitch, double yaw,
                         std::optional<std::uint64_t> mask) -> NodeSample {
    auto sim = MakeSim(rasterize);
    auto& cam = sim.add<CameraNode>("front_left_camera");
    sim.step(100ms);
    const auto stamp_ns = static_cast<std::uint64_t>(sim.now().nanos());
    const geometry::OdometrySample odom{stamp_ns, geometry::Pose2d{x, y, yaw},
                                        geometry::Twist2d{0.0, 0.0, 0.0}};
    const sim::ChassisPose chassis{stamp_ns, x,   y,   z,   roll, pitch, yaw,
                                   0.0,      0.0, 0.0, 0.0, 0.0,  0.0};
    sim::VisionVisibility vis{};
    if (mask.has_value()) {
      vis.mutate_sample_time_ns(stamp_ns);
      vis.mutate_camera_count(1);
      vis.mutate_tag_count(10);
      vis.mutable_camera_id()->Mutate(0, fnv1a("front_left_camera"));
      vis.mutable_visible_tag_mask()->Mutate(0, *mask);
      sim.publish(sim::topics::kVision, vis);
    }
    sim.publish(sim::topics::kChassis, chassis);
    sim.publish(sim::topics::kState, odom);
    sim.step(10ms);
    if (rasterize) {
      for (int i = 0; i < 1000; ++i) {
        if (mask.has_value()) sim.publish(sim::topics::kVision, vis);
        sim.publish(sim::topics::kChassis, chassis);
        sim.publish(sim::topics::kState, odom);
        sim.step(1ms);
        EXPECT_TRUE(cam.WaitForSimWorker(60s));
        const auto obs =
            sim.latest<geometry::PoseObservation>("/front_left_camera/state");
        if (obs.has_value() && obs->sample_time_ns() == stamp_ns) break;
      }
    }
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    EXPECT_TRUE(obs.has_value());
    EXPECT_TRUE(st.has_value());
    return {obs.value_or(geometry::PoseObservation{}),
            st.value_or(vision::VisionStatus{})};
  };

  auto cfg_sim = MakeSim(/*rasterize=*/true);
  auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
  const auto pcfg = cfg_cam.pipeline_config();

  struct Case {
    const char* name;
    double x, y, z, roll, pitch, yaw;
    std::optional<std::uint64_t> mask;
    std::uint32_t expected_tags;
    bool check_3d;
  };
  const std::vector<Case> cases = {
      {"pitch_only_3tags", 2.7, 4.0, 0.0, 0.0, 0.14, 0.0, std::nullopt, 3u,
       true},
      {"roll_only_3tags", 2.7, 4.0, 0.0, 0.12, 0.0, 0.0, std::nullopt, 3u,
       true},
      {"z_elevated_3tags", 2.7, 4.0, 0.18, 0.0, 0.0, 0.0, std::nullopt, 3u,
       true},
      {"combined_6dof_all_tags", 2.7, 4.0, 0.10, -0.07, 0.10, 0.04,
       std::nullopt, 3u, true},
      {"combined_6dof_occluded_tag2", 2.7, 4.0, 0.10, 0.06, 0.09, -0.03,
       (1ULL << 0) | (1ULL << 2), 2u, true},
      {"pitch_clips_top_tag2_leaves_1_and_3", 2.7, 4.0, 0.0, 0.0, 0.20, 0.0,
       std::nullopt, 2u, true},
      {"z_elevation_restores_tag2_under_pitch", 2.7, 4.0, 0.20, 0.0, 0.20, 0.0,
       std::nullopt, 3u, true},
      {"roll_clips_side_tag_under_pitch", 2.7, 4.0, 0.0, 0.28, 0.15, 0.0,
       std::nullopt, 2u, true},
      {"single_tag_occluded_to_tag2", 2.7, 4.0, 0.05, 0.02, 0.03, 0.0,
       (1ULL << 1), 1u, false},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    const auto T_true = make_se3(c.x, c.y, c.z, c.roll, c.pitch, c.yaw);
    const auto ref = RunReferencePipeline(
        pcfg, T_true, pcfg.extrinsics.value().ToRobotFromCamera(), c.mask);
    ASSERT_TRUE(ref.pose.valid) << ref.error_message;
    EXPECT_EQ(ref.pose.tag_count, c.expected_tags);
    if (c.check_3d) {
      // Multi-tag VisionPipeline recovers the true 3D position and attitude.
      EXPECT_NEAR(ref.pose.pose_3d.x_m, c.x, 0.03);
      EXPECT_NEAR(ref.pose.pose_3d.y_m, c.y, 0.03);
      EXPECT_NEAR(ref.pose.pose_3d.z_m, c.z, 0.03);
      const auto R_solved = ref.pose.pose_3d.ToSE3().R;
      const double solved_pitch =
          std::asin(std::clamp(-R_solved[6], -1.0, 1.0));
      const double solved_roll = std::atan2(R_solved[7], R_solved[8]);
      EXPECT_NEAR(solved_roll, c.roll, 0.02);
      EXPECT_NEAR(solved_pitch, c.pitch, 0.02);
    }

    const auto direct = sample_6dof(/*rasterize=*/false, c.x, c.y, c.z, c.roll,
                                    c.pitch, c.yaw, c.mask);
    const auto raster = sample_6dof(/*rasterize=*/true, c.x, c.y, c.z, c.roll,
                                    c.pitch, c.yaw, c.mask);
    ASSERT_TRUE(direct.obs.valid());
    ASSERT_TRUE(raster.obs.valid());
    EXPECT_EQ(direct.obs.tag_count(), c.expected_tags);
    EXPECT_EQ(raster.obs.tag_count(), c.expected_tags);

    // Raster CameraNode matches VisionPipeline bit-for-bit.
    EXPECT_DOUBLE_EQ(raster.obs.pose().x_m(), ref.pose.pose_2d.x_m);
    EXPECT_DOUBLE_EQ(raster.obs.pose().y_m(), ref.pose.pose_2d.y_m);
    EXPECT_DOUBLE_EQ(raster.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad);
    EXPECT_DOUBLE_EQ(raster.obs.x_std_m(), ref.pose.x_std_m);
    EXPECT_DOUBLE_EQ(raster.obs.y_std_m(), ref.pose.y_std_m);
    EXPECT_DOUBLE_EQ(raster.obs.yaw_std_rad(), ref.pose.yaw_std_rad);

    // Direct projection matches VisionPipeline within pixel-quantization tol.
    EXPECT_NEAR(direct.obs.pose().x_m(), ref.pose.pose_2d.x_m, 0.03);
    EXPECT_NEAR(direct.obs.pose().y_m(), ref.pose.pose_2d.y_m, 0.03);
    EXPECT_NEAR(direct.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad, 0.02);
  }

  // Parity on enable_pose_sanity_gates: airborne z (> 0.35 m) and excessive
  // roll (> 0.35 rad) are rejected identically by Direct and Raster.
  for (const auto& bad : std::vector<Case>{
           {"airborne_z_rejected", 2.7, 4.0, 0.40, 0.0, 0.0, 0.0, std::nullopt,
            0u, false},
           {"excessive_roll_rejected", 2.7, 4.0, 0.0, 0.40, 0.0, 0.0,
            std::nullopt, 0u, false},
       }) {
    SCOPED_TRACE(bad.name);
    const auto direct = sample_6dof(/*rasterize=*/false, bad.x, bad.y, bad.z,
                                    bad.roll, bad.pitch, bad.yaw, bad.mask);
    const auto raster = sample_6dof(/*rasterize=*/true, bad.x, bad.y, bad.z,
                                    bad.roll, bad.pitch, bad.yaw, bad.mask);
    EXPECT_FALSE(direct.obs.valid());
    EXPECT_FALSE(raster.obs.valid());
  }
}

}  // namespace
}  // namespace talos_vision
