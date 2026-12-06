// VIS-3 differential parity tests: verify @talos_vision's CameraNode
// (both rasterize=true and rasterize=false) matches vision::VisionPipeline's
// ProcessFrame and 2026-robot's pose, covariance, range rejection, mount error,
// and timing lag/offset contracts on identical inputs.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <memory>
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
#include "sim/topics.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"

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
                            std::string_view node_overrides = {}) {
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
       << node_overrides
       << "[subsystems.front_left_camera.camera]\n"
       << "pixel_noise_std = 0.0\n"
       << "sensor_noise_std_gray = 0.0\n"
       << "exposure_gain_std = 0.0\n"
       << "pitch_rad = 0.0\n"
       << camera_overrides;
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
    const auto expected_stamp =
        CameraNode::CorrectCaptureTimestamp(truth.sample_time_ns(),
                                            cam.latency_offset_ns(),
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
  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  EXPECT_TRUE(obs.has_value());
  EXPECT_TRUE(st.has_value());
  return {obs.value_or(geometry::PoseObservation{}),
          st.value_or(vision::VisionStatus{})};
}

vision::FrameResult RunReferencePipeline(
    const vision::PipelineConfig& cfg, geometry::Pose2d pose,
    const gpu_apriltags::SE3& T_robot_cam_actual) {
  const auto T_field_robot_true =
      vision::MakeFieldRobotPose(pose.x_m(), pose.y_m(), pose.yaw_rad());
  const auto T_robot_cam_believed = cfg.extrinsics.ToRobotFromCamera();
  const auto T_sim_robot = T_field_robot_true.compose(T_robot_cam_actual)
                               .compose(T_robot_cam_believed.inverse());

  std::vector<std::uint8_t> pixels;
  vision::SyntheticRenderOptions opts;
  opts.noise_sigma = 0.0;
  opts.min_range_m = 0.1;
  opts.max_range_m = std::max(15.0, cfg.max_tag_range_m);
  opts.min_facing_cos = 0.2;
  opts.min_tag_edge_px = 4.0;
  vision::RenderFieldTagsGray8(cfg.layout, cfg.camera_model, cfg.extrinsics,
                               T_sim_robot, pixels, opts);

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

// VIS-3: CameraNode (rasterize=true) must match VisionPipeline::ProcessFrame
// identically on pose, covariance, tag count, and range rejection.
TEST(VisionParityTest, RasterCameraNodeMatchesVisionPipelineExactly) {
  auto cfg_sim = MakeSim(/*rasterize=*/true);
  auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
  const auto pcfg = cfg_cam.pipeline_config();

  for (const auto& pose : {geometry::Pose2d{2.7, 4.0, 0.05},
                           geometry::Pose2d{3.2, 3.6, -0.08}}) {
    const auto ref =
        RunReferencePipeline(pcfg, pose, pcfg.extrinsics.ToRobotFromCamera());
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

// VIS-3: Direct projection (rasterize=false) matches VisionPipeline on pose,
// covariance floors/scale, and range rejection.
TEST(VisionParityTest, DirectProjectionMatchesVisionPipelineAndRangeRejection) {
  const geometry::Pose2d pose{2.7, 4.0, 0.04};
  auto cfg_sim = MakeSim(/*rasterize=*/false);
  auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
  const auto pcfg = cfg_cam.pipeline_config();

  const auto ref =
      RunReferencePipeline(pcfg, pose, pcfg.extrinsics.ToRobotFromCamera());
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

  // Tight max_range_m rejects every visible tag in all three paths.
  auto tight_cfg = pcfg;
  tight_cfg.max_tag_range_m = 1.0;
  const auto ref_rej = RunReferencePipeline(
      tight_cfg, pose, tight_cfg.extrinsics.ToRobotFromCamera());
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

// VIS-3: Mount perturbations produce identical physical observation bias across
// direct projection, rasterized CameraNode, and VisionPipeline::ProcessFrame.
TEST(VisionParityTest, MountPerturbationsMatchAcrossDirectRasterAndPipeline) {
  const geometry::Pose2d pose{2.7, 4.0, 0.0};
  constexpr double kDx = 0.06;
  constexpr double kDy = -0.04;
  constexpr double kDyaw = 0.025;

  const std::string overrides =
      "sim_mount_error_x_m = 0.06\n"
      "sim_mount_error_y_m = -0.04\n"
      "sim_mount_error_yaw_rad = 0.025\n";

  const auto direct = SampleCameraNode(/*rasterize=*/false, pose, overrides);
  const auto raster = SampleCameraNode(/*rasterize=*/true, pose, overrides);
  ASSERT_TRUE(direct.obs.valid());
  ASSERT_TRUE(raster.obs.valid());

  // Build matching actual mount in NWU frame for direct VisionPipeline call.
  auto cfg_sim = MakeSim(/*rasterize=*/true);
  auto& cfg_cam = cfg_sim.add<CameraNode>("front_left_camera");
  const auto pcfg = cfg_cam.pipeline_config();
  constexpr gpu_apriltags::Mat3 kR_nwu_opt = {0.0, 0.0, 1.0,  -1.0, 0.0,
                                              0.0, 0.0, -1.0, 0.0};
  gpu_apriltags::SE3 T_opt_to_nwu;
  T_opt_to_nwu.R = gpu_apriltags::mat3_transpose(kR_nwu_opt);
  gpu_apriltags::SE3 T_delta;
  const double c = std::cos(kDyaw), s = std::sin(kDyaw);
  T_delta.R = {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
  T_delta.t = {kDx, kDy, 0.0};
  gpu_apriltags::SE3 T_nwu_to_opt;
  T_nwu_to_opt.R = kR_nwu_opt;
  const auto T_actual = pcfg.extrinsics.ToRobotFromCamera()
                            .compose(T_opt_to_nwu)
                            .compose(T_delta)
                            .compose(T_nwu_to_opt);

  const auto ref = RunReferencePipeline(pcfg, pose, T_actual);
  ASSERT_TRUE(ref.pose.valid);

  // Raster CameraNode and VisionPipeline must match bit-for-bit.
  EXPECT_DOUBLE_EQ(raster.obs.pose().x_m(), ref.pose.pose_2d.x_m);
  EXPECT_DOUBLE_EQ(raster.obs.pose().y_m(), ref.pose.pose_2d.y_m);
  EXPECT_DOUBLE_EQ(raster.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad);

  // Direct projection matches VisionPipeline on the perturbed mount within tight
  // pixel-quantization tolerance.
  EXPECT_NEAR(direct.obs.pose().x_m(), ref.pose.pose_2d.x_m, 0.03);
  EXPECT_NEAR(direct.obs.pose().y_m(), ref.pose.pose_2d.y_m, 0.03);
  EXPECT_NEAR(direct.obs.pose().yaw_rad(), ref.pose.pose_2d.yaw_rad, 0.01);
}

// VIS-3: Timing lag & latency offset obey identical contract in both modes.
TEST(VisionParityTest, LagAndLatencyOffsetParityAcrossDirectAndRaster) {
  const geometry::Pose2d pose{2.7, 4.0, 0.02};
  const std::string overrides =
      "sim_timestamp_lag_us = 30000\nlatency_offset_us = 10000\n";

  const auto direct = SampleCameraNode(/*rasterize=*/false, pose, overrides);
  const auto raster = SampleCameraNode(/*rasterize=*/true, pose, overrides);
  ASSERT_TRUE(direct.obs.valid());
  ASSERT_TRUE(raster.obs.valid());

  // Truth stamped at 100 ms -> +30 ms lag - 10 ms offset = 120 ms.
  EXPECT_EQ(direct.obs.sample_time_ns(), 120'000'000ULL);
  EXPECT_EQ(raster.obs.sample_time_ns(), 120'000'000ULL);
  EXPECT_NEAR(direct.obs.pose().x_m(), raster.obs.pose().x_m(), 0.03);
  EXPECT_NEAR(direct.obs.pose().y_m(), raster.obs.pose().y_m(), 0.03);
  EXPECT_NEAR(direct.obs.pose().yaw_rad(), raster.obs.pose().yaw_rad(), 0.015);
}

}  // namespace
}  // namespace talos_vision
