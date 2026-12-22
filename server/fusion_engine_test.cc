#include "server/camera_quarantine.hpp"
#include "server/fusion_engine.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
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

constexpr double kTestFocalPx = 760.0;
constexpr double kTestCxPx = 640.0;
constexpr double kTestCyPx = 360.0;
constexpr int kTestWidthPx = 1280;
constexpr int kTestHeightPx = 720;

constexpr double kTestFieldLengthM = 16.541;
constexpr double kTestFieldWidthM = 8.069;
constexpr double kTestThresholdM = kDefaultFusionDisagreementThresholdM;
constexpr double kTestThresholdDeg = kDefaultFusionDisagreementThresholdDeg;
constexpr int64_t kSyncWindow50MsNs = 50LL * vision::kNsPerMs;
constexpr int64_t kBaseTimeNs = 10'000'000'000LL;

gpu_apriltags::CameraModel MakeTestCameraModel() {
  return gpu_apriltags::CameraModel::make_pinhole(
      kTestFocalPx, kTestFocalPx, kTestCxPx, kTestCyPx, kTestWidthPx,
      kTestHeightPx);
}

FieldLayout MakeWallLayout(
    double wall_x_m,
    const std::vector<std::array<double, 3>>& tag_xyzs,
    double field_length_m = kTestFieldLengthM,
    double field_width_m = kTestFieldWidthM,
    FieldOriginConvention origin_convention =
        FieldOriginConvention::kBlueWallLegacy,
    double tag_yaw_rad = std::numbers::pi) {
  FieldLayout layout;
  layout.name = "Fusion Unit Test Wall";
  layout.length_m = field_length_m;
  layout.width_m = field_width_m;
  layout.origin_convention = origin_convention;
  const auto R_wpi_at = WpilibTagFromAprilTagFrame();
  int32_t next_id = 1;
  for (const auto& pos : tag_xyzs) {
    const auto T_wpi =
        MakeFieldRobotPose(wall_x_m + pos[0], pos[1], tag_yaw_rad, pos[2]);
    FieldTag ft;
    ft.id = next_id++;
    ft.tag_size_m = vision::kFrcAprilTagSizeM;
    ft.wpi_pose = Pose3d::FromSE3(T_wpi);
    ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_wpi.R, R_wpi_at);
    ft.T_field_tag_at.t = T_wpi.t;
    layout.tags.push_back(ft);
    layout.solver_layout.add_tag(ft.id, ft.T_field_tag_at, ft.tag_size_m);
  }
  return layout;
}

FrameResult MakePoseFrameResult(int64_t capture_ns,
                                double x_m,
                                double y_m,
                                double yaw_rad,
                                uint32_t tag_count = 2,
                                double xy_std_m = 0.04,
                                double yaw_std_rad = 0.03,
                                const std::string& trust = "multi_tag") {
  FrameResult r;
  r.success = true;
  r.capture_time_ns = capture_ns;
  r.pose_trust = trust;
  r.pose.valid = true;
  r.pose.timestamp_ns = capture_ns;
  r.pose.tag_count = tag_count;
  r.pose.pose_2d = Pose2d{x_m, y_m, yaw_rad};
  r.pose.pose_3d = Pose3d::FromSE3(MakeFieldRobotPose(x_m, y_m, yaw_rad, 0.0));
  r.pose.x_std_m = xy_std_m;
  r.pose.y_std_m = xy_std_m;
  r.pose.yaw_std_rad = yaw_std_rad;
  return r;
}

PerCameraFusionInput MakeSimpleCameraInput(uint32_t id,
                                           const std::string& key,
                                           const std::string& name,
                                           const FrameResult& res) {
  PerCameraFusionInput in;
  in.stable_key = key;
  in.name = name;
  in.camera_id = id;
  in.enabled = true;
  in.fault_active = false;
  in.calibrated_for_resolution = true;
  in.capture_time_ns = res.capture_time_ns;
  in.pose_trust = res.pose_trust;
  in.extrinsics = CameraExtrinsics{};
  in.result = res;
  return in;
}

PerCameraFusionInput MakeRenderedCameraInput(
    uint32_t id,
    const std::string& key,
    const std::string& name,
    const FieldLayout& layout,
    const gpu_apriltags::CameraModel& cam_model,
    const CameraExtrinsics& ext,
    const gpu_apriltags::SE3& T_field_robot,
    int64_t capture_ns,
    double xy_std_m = 0.04,
    double yaw_std_rad = 0.03) {
  std::vector<uint8_t> gray;
  const auto gt =
      RenderFieldTagsGray8(layout, cam_model, ext, T_field_robot, gray);

  PerCameraFusionInput in;
  in.stable_key = key;
  in.name = name;
  in.camera_id = id;
  in.enabled = true;
  in.fault_active = false;
  in.calibrated_for_resolution = true;
  in.capture_time_ns = capture_ns;
  in.pose_trust = (gt.size() >= 2) ? "multi_tag" : "single_tag_low_trust";
  in.camera_model = cam_model;
  in.extrinsics = ext;

  const Pose3d p3 = Pose3d::FromSE3(T_field_robot);
  const Pose2d p2 = p3.ToPose2d();
  in.result.success = true;
  in.result.capture_time_ns = capture_ns;
  in.result.pose_trust = in.pose_trust;
  in.result.pose.valid = !gt.empty();
  in.result.pose.timestamp_ns = capture_ns;
  in.result.pose.tag_count = static_cast<uint32_t>(gt.size());
  in.result.pose.pose_2d = p2;
  in.result.pose.pose_3d = p3;
  in.result.pose.x_std_m = xy_std_m;
  in.result.pose.y_std_m = xy_std_m;
  in.result.pose.yaw_std_rad = yaw_std_rad;

  for (const auto& g : gt) {
    TagDetection td;
    td.tag_id = g.tag_id;
    td.valid = true;
    td.corners_px = g.corners_px;
    td.range_m = g.range_m;
    td.decision_margin = 60.0;
    in.result.tags.push_back(td);
  }
  return in;
}

// ============================================================================
// 1. Frame Pairing: Stale-Anchor Lock-In Prevention
// ============================================================================

TEST(FusionEngineUnitTest, SightlinesUseValidLayoutTagsFromSelectedFrame) {
  const auto layout = MakeWallLayout(5.0, {{0, 1, 1}, {0, 2, 1}});
  auto frame = MakePoseFrameResult(kBaseTimeNs, 1, 1, 0);
  frame.tags = {TagDetection{.tag_id = 1},
                TagDetection{.tag_id = 2, .valid = false},
                TagDetection{.tag_id = 99}};
  const auto input = MakeSimpleCameraInput(0, "front", "Front", frame);
  const auto fused = ComputeMultiCameraFusion(
      {input}, layout, kTestThresholdM, kTestThresholdDeg);
  const auto poses = ToJson(fused).at("per_camera_poses");
  ASSERT_EQ(poses.size(), 1u);
  EXPECT_EQ(poses.at(0).at("visible_tag_ids"), nlohmann::json::array({1}));
}

TEST(FusionEngineUnitTest,
     SelectSynchronizedFramesPrefersFresherPairOverOlderTighterPair) {
  const int64_t now_ns = kBaseTimeNs;
  // Older pair at ~400 ms old (still < 500 ms stale threshold) with tiny 1 ms
  // spread; fresh pair at ~10 ms old with 12 ms spread (well within 50 ms).
  const int64_t old_t0 = now_ns - 400LL * vision::kNsPerMs;
  const int64_t old_t1 = now_ns - 401LL * vision::kNsPerMs;
  const int64_t fresh_t0 = now_ns - 10LL * vision::kNsPerMs;
  const int64_t fresh_t1 = now_ns - 22LL * vision::kNsPerMs;

  const FrameResult c0_old = MakePoseFrameResult(old_t0, 1.0, 2.0, 0.0);
  const FrameResult c0_fresh = MakePoseFrameResult(fresh_t0, 3.0, 4.0, 0.1);
  const FrameResult c1_old = MakePoseFrameResult(old_t1, 1.01, 2.0, 0.0);
  const FrameResult c1_fresh = MakePoseFrameResult(fresh_t1, 3.01, 4.0, 0.1);

  std::vector<PerCameraFusionInput> latest = {
      MakeSimpleCameraInput(0, "cam-0", "front-left", c0_fresh),
      MakeSimpleCameraInput(1, "cam-1", "front-right", c1_fresh),
  };
  std::vector<std::vector<FrameResult>> recent = {
      {c0_old, c0_fresh},
      {c1_old, c1_fresh},
  };

  const SynchronizedSelection sel = SelectSynchronizedCameraFrames(
      latest, recent, now_ns, vision::kStaleFrameThresholdMs,
      kSyncWindow50MsNs);

  ASSERT_EQ(sel.inputs.size(), 2u);
  EXPECT_EQ(sel.matched_count, 2u);
  EXPECT_EQ(sel.newest_cap_ns, fresh_t0);
  EXPECT_EQ(sel.inputs[0].capture_time_ns, fresh_t0);
  EXPECT_EQ(sel.inputs[1].capture_time_ns, fresh_t1);
  EXPECT_NEAR(sel.inputs[0].result.pose.pose_2d.x_m, 3.0, 1e-9);
  EXPECT_NEAR(sel.inputs[1].result.pose.pose_2d.x_m, 3.01, 1e-9);
  EXPECT_TRUE(sel.inputs[0].pre_exclude_reason.empty());
  EXPECT_TRUE(sel.inputs[1].pre_exclude_reason.empty());
}

// ============================================================================
// 2. Frame Pairing: Partial Match Does Not Poison ComputeMultiCameraFusion
// ============================================================================

TEST(FusionEngineUnitTest,
     SelectSynchronizedFramesPartialMatchExcludesNewerUnmatchedCamera) {
  const int64_t now_ns = kBaseTimeNs;
  // cam0 and cam1 match within 5 ms at t = now - 90 ms; cam2 arrived much
  // newer at t = now - 10 ms (80 ms ahead > 50 ms sync window).
  const int64_t pair_t0 = now_ns - 90LL * vision::kNsPerMs;
  const int64_t pair_t1 = now_ns - 95LL * vision::kNsPerMs;
  const int64_t unmatched_t2 = now_ns - 10LL * vision::kNsPerMs;

  const FrameResult r0 = MakePoseFrameResult(pair_t0, 3.00, 4.00, 0.10);
  const FrameResult r1 = MakePoseFrameResult(pair_t1, 3.02, 4.01, 0.11);
  const FrameResult r2 = MakePoseFrameResult(unmatched_t2, 3.20, 4.00, 0.10);

  std::vector<PerCameraFusionInput> latest = {
      MakeSimpleCameraInput(0, "cam-0", "front-left", r0),
      MakeSimpleCameraInput(1, "cam-1", "front-right", r1),
      MakeSimpleCameraInput(2, "cam-2", "rear-left", r2),
  };
  std::vector<std::vector<FrameResult>> recent = {{r0}, {r1}, {r2}};

  const SynchronizedSelection sel = SelectSynchronizedCameraFrames(
      latest, recent, now_ns, vision::kStaleFrameThresholdMs,
      kSyncWindow50MsNs);

  ASSERT_EQ(sel.inputs.size(), 3u);
  EXPECT_EQ(sel.matched_count, 2u);
  // newest_cap_ns must reflect ONLY the matched pair, NOT cam2's 80 ms newer
  // unmatched frame.
  EXPECT_EQ(sel.newest_cap_ns, pair_t0);
  EXPECT_TRUE(sel.inputs[0].pre_exclude_reason.empty());
  EXPECT_TRUE(sel.inputs[1].pre_exclude_reason.empty());
  EXPECT_EQ(sel.inputs[2].pre_exclude_reason, "timestamp_spread");

  // Passing selected inputs to ComputeMultiCameraFusion must fuse the matched
  // pair cleanly rather than rejecting both cam0 and cam1 via cam2's timestamp.
  FieldLayout empty_layout;
  const FusionSnapshot fused = ComputeMultiCameraFusion(
      sel.inputs, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns);

  ASSERT_TRUE(fused.valid);
  EXPECT_FALSE(fused.disagreement_alert);
  ASSERT_EQ(fused.contributing_cameras.size(), 2u);
  EXPECT_EQ(fused.contributing_cameras[0], "front-left");
  EXPECT_EQ(fused.contributing_cameras[1], "front-right");
  ASSERT_EQ(fused.per_camera_poses.size(), 3u);
  EXPECT_TRUE(fused.per_camera_poses[0].included_in_fusion);
  EXPECT_TRUE(fused.per_camera_poses[1].included_in_fusion);
  EXPECT_FALSE(fused.per_camera_poses[2].included_in_fusion);
  EXPECT_EQ(fused.per_camera_poses[2].exclude_reason, "timestamp_spread");
}

TEST(FusionEngineUnitTest,
     SelectSynchronizedFramesPreservesNonSyncExcludeReasonAndNewestPoseCap) {
  const int64_t now_ns = kBaseTimeNs;
  const int64_t t0 = now_ns - 20LL * vision::kNsPerMs;
  const int64_t t1 = now_ns - 100LL * vision::kNsPerMs;
  const int64_t invalid_t2 = now_ns - 5LL * vision::kNsPerMs;

  const FrameResult r0 = MakePoseFrameResult(t0, 3.0, 4.0, 0.0);
  const FrameResult r1 = MakePoseFrameResult(t1, 3.0, 4.0, 0.0);
  FrameResult r2_invalid;
  r2_invalid.capture_time_ns = invalid_t2;
  r2_invalid.pose.valid = false;
  r2_invalid.pose_trust = "invalid";

  // No pair within 50 ms: newest_cap_ns must ignore r2_invalid's newer stamp.
  std::vector<PerCameraFusionInput> latest = {
      MakeSimpleCameraInput(0, "cam-0", "front-left", r0),
      MakeSimpleCameraInput(1, "cam-1", "front-right", r1),
      MakeSimpleCameraInput(2, "cam-2", "rear-left", r2_invalid),
  };
  const SynchronizedSelection sel_none = SelectSynchronizedCameraFrames(
      latest, {{r0}, {r1}, {r2_invalid}}, now_ns,
      vision::kStaleFrameThresholdMs, kSyncWindow50MsNs);
  EXPECT_EQ(sel_none.matched_count, 0u);
  EXPECT_EQ(sel_none.newest_cap_ns, t0);

  // When cam0 & cam1 do match, disabled cam2 must keep "disabled" (not
  // overwritten with "timestamp_spread").
  const FrameResult r1_sync =
      MakePoseFrameResult(t0 - 10LL * vision::kNsPerMs, 3.0, 4.0, 0.0);
  latest[1] = MakeSimpleCameraInput(1, "cam-1", "front-right", r1_sync);
  latest[2].enabled = false;
  const SynchronizedSelection sel_dis = SelectSynchronizedCameraFrames(
      latest, {{r0}, {r1_sync}, {r2_invalid}}, now_ns,
      vision::kStaleFrameThresholdMs, kSyncWindow50MsNs);
  EXPECT_EQ(sel_dis.matched_count, 2u);
  EXPECT_TRUE(sel_dis.inputs[2].pre_exclude_reason.empty());

  FieldLayout empty_layout;
  const FusionSnapshot fused = ComputeMultiCameraFusion(
      sel_dis.inputs, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns);
  ASSERT_TRUE(fused.valid);
  EXPECT_EQ(fused.per_camera_poses[2].exclude_reason, "disabled");
}

// ============================================================================
// 3. Gyro Yaw Propagation Across Asynchronous Camera Timestamps During Spin
// ============================================================================

TEST(FusionEngineUnitTest,
     GyroYawPropagationEliminatesFalseDisagreementAndAlignsJointSolveDuringSpin) {
  const auto cam_model = MakeTestCameraModel();
  const FieldLayout layout = MakeWallLayout(
      5.0, {{0.0, 3.2, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.8, 0.90}});
  // Off-center front-left and front-right cameras with non-zero lever arms.
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.20, 0.45, 5.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.20, 0.45, -5.0, -5.0, 0.0);

  // Robot spins rapidly at 3.5 rad/s across a 50 ms inter-camera spread:
  // delta_yaw = 3.5 * 0.050 = 0.175 rad (~10.03 deg > 8.0 deg threshold).
  constexpr double kSpinRateRadS = 3.5;
  constexpr double kRobotXM = 2.0;
  constexpr double kRobotYM = 4.0;
  constexpr double kBaseYawRad = -0.08;
  const int64_t t0_ns = kBaseTimeNs - 60LL * vision::kNsPerMs;
  const int64_t t1_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const int64_t now_ns = kBaseTimeNs;

  auto yaw_at = [&](int64_t ts_ns) -> double {
    const double dt_s =
        static_cast<double>(ts_ns - t0_ns) * vision::kSecondsPerNs;
    return kBaseYawRad + kSpinRateRadS * dt_s;
  };

  GyroHistoryBuffer gyro;
  for (int step_ms = -20; step_ms <= 80; step_ms += 5) {
    const int64_t ts = t0_ns + static_cast<int64_t>(step_ms) * vision::kNsPerMs;
    gyro.AddSample(ts, yaw_at(ts), kSpinRateRadS);
  }

  const auto T_robot_t0 = MakeFieldRobotPose(kRobotXM, kRobotYM, yaw_at(t0_ns));
  const auto T_robot_t1 = MakeFieldRobotPose(kRobotXM, kRobotYM, yaw_at(t1_ns));

  std::vector<PerCameraFusionInput> inputs = {
      MakeRenderedCameraInput(0, "cam-0", "front-left", layout, cam_model, ext0,
                              T_robot_t0, t0_ns),
      MakeRenderedCameraInput(1, "cam-1", "front-right", layout, cam_model,
                              ext1, T_robot_t1, t1_ns),
  };
  ASSERT_GE(inputs[0].result.tags.size(), 2u);
  ASSERT_GE(inputs[1].result.tags.size(), 2u);

  // Without gyro_history: 10.03 deg heading difference triggers false
  // disagreement_alert and invalidates fusion.
  const FusionSnapshot no_gyro = ComputeMultiCameraFusion(
      inputs, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns,
      /*gyro_history=*/nullptr);
  EXPECT_FALSE(no_gyro.valid);
  EXPECT_TRUE(no_gyro.disagreement_alert);
  EXPECT_GT(no_gyro.max_disagreement_deg, 9.5);

  // With gyro_history: both disagreement checking and solve_multi_camera()
  // propagate extrinsics/poses to t_ref, eliminating the false alert and
  // recovering the exact pose at t_ref.
  const FusionSnapshot with_gyro = ComputeMultiCameraFusion(
      inputs, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns, &gyro);
  ASSERT_TRUE(with_gyro.valid);
  EXPECT_FALSE(with_gyro.disagreement_alert);
  EXPECT_LT(with_gyro.max_disagreement_deg, 0.25);
  EXPECT_EQ(with_gyro.contributing_cameras.size(), 2u);
  const double expected_yaw_at_ref = yaw_at(with_gyro.timestamp_ns);
  EXPECT_NEAR(with_gyro.pose_2d.x_m, kRobotXM, 0.01);
  EXPECT_NEAR(with_gyro.pose_2d.y_m, kRobotYM, 0.01);
  EXPECT_NEAR(with_gyro.pose_2d.yaw_rad, expected_yaw_at_ref, 0.01);

  // Combined gyro_history + MegaTag2 imu_prior queried at newest_cap_ns (t1):
  // fusion must resynchronize the heading prior to t_ref rather than pulling
  // the solved yaw toward t1.
  const auto imu_at_newest = gyro.Interpolate(t1_ns);
  ASSERT_TRUE(imu_at_newest.has_value());
  const FusionSnapshot with_gyro_and_imu = ComputeMultiCameraFusion(
      inputs, layout, kTestThresholdM, kTestThresholdDeg, &(*imu_at_newest),
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns, &gyro);
  ASSERT_TRUE(with_gyro_and_imu.valid);
  EXPECT_FALSE(with_gyro_and_imu.disagreement_alert);
  EXPECT_NEAR(with_gyro_and_imu.pose_2d.x_m, kRobotXM, 0.01);
  EXPECT_NEAR(with_gyro_and_imu.pose_2d.y_m, kRobotYM, 0.01);
  EXPECT_NEAR(with_gyro_and_imu.pose_2d.yaw_rad,
              yaw_at(with_gyro_and_imu.timestamp_ns), 0.01);
}

TEST(FusionEngineUnitTest, GyroYawPropagationHandlesPiWrapAround) {
  const int64_t t0_ns = kBaseTimeNs - 50LL * vision::kNsPerMs;
  const int64_t t1_ns = kBaseTimeNs;
  const int64_t now_ns = kBaseTimeNs + 5LL * vision::kNsPerMs;
  // Crosses +pi -> -pi at 4.0 rad/s over 50 ms (0.20 rad = 11.46 deg).
  const double yaw0 = std::numbers::pi - 0.08;
  const double yaw1 = -std::numbers::pi + 0.12;

  GyroHistoryBuffer gyro;
  gyro.AddSample(t0_ns, yaw0, 4.0);
  gyro.AddSample(t0_ns + 25LL * vision::kNsPerMs,
                 std::atan2(std::sin(yaw0 + 0.10), std::cos(yaw0 + 0.10)), 4.0);
  gyro.AddSample(t1_ns, yaw1, 4.0);

  std::vector<PerCameraFusionInput> inputs = {
      MakeSimpleCameraInput(0, "c0", "c0",
                            MakePoseFrameResult(t0_ns, 3.0, 4.0, yaw0)),
      MakeSimpleCameraInput(1, "c1", "c1",
                            MakePoseFrameResult(t1_ns, 3.0, 4.0, yaw1)),
  };

  FieldLayout empty_layout;
  const FusionSnapshot fused = ComputeMultiCameraFusion(
      inputs, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns, &gyro);
  ASSERT_TRUE(fused.valid);
  EXPECT_FALSE(fused.disagreement_alert);
  EXPECT_LT(fused.max_disagreement_deg, 0.25);
}

// ============================================================================
// 4. Consensus Outlier Rejection (N >= 3) & 2-Camera Fail-Closed Preservation
// ============================================================================

TEST(FusionEngineUnitTest,
     ThreeCameraConsensusExcludesWildOutlierAndFusesAgreeingPair) {
  const auto cam_model = MakeTestCameraModel();
  const FieldLayout layout = MakeWallLayout(
      5.0, {{0.0, 3.2, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.8, 0.90}});
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.20, 0.45, 5.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.20, 0.45, -5.0, -5.0, 0.0);
  const auto ext2 =
      CameraExtrinsics::FromXyzYprDeg(-0.20, 0.0, 0.45, 0.0, -5.0, 0.0);

  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const auto T_good = MakeFieldRobotPose(2.0, 4.0, 0.05);

  std::vector<PerCameraFusionInput> inputs = {
      MakeRenderedCameraInput(0, "k0", "front-left", layout, cam_model, ext0,
                              T_good, cap_ns),
      MakeRenderedCameraInput(1, "k1", "front-right", layout, cam_model, ext1,
                              T_good, cap_ns),
      // Camera 2 has a wildly corrupted pose (off by 2.2 m and 40 deg).
      MakeSimpleCameraInput(
          2, "k2", "rear-bad",
          MakePoseFrameResult(cap_ns, 4.2, 4.0,
                              0.05 + 40.0 * vision::kDegToRad)),
  };
  inputs[2].camera_model = cam_model;
  inputs[2].extrinsics = ext2;

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      inputs, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);

  ASSERT_TRUE(fused.valid);
  EXPECT_FALSE(fused.disagreement_alert);
  EXPECT_GT(fused.max_disagreement_m, 2.0);
  EXPECT_GT(fused.max_disagreement_deg, 35.0);
  ASSERT_EQ(fused.contributing_cameras.size(), 2u);
  EXPECT_EQ(fused.contributing_cameras[0], "front-left");
  EXPECT_EQ(fused.contributing_cameras[1], "front-right");
  ASSERT_EQ(fused.per_camera_poses.size(), 3u);
  EXPECT_TRUE(fused.per_camera_poses[0].included_in_fusion);
  EXPECT_TRUE(fused.per_camera_poses[1].included_in_fusion);
  EXPECT_FALSE(fused.per_camera_poses[2].included_in_fusion);
  EXPECT_EQ(fused.per_camera_poses[2].exclude_reason, "pose_outlier");
  EXPECT_NEAR(fused.pose_2d.x_m, 2.0, 0.01);
  EXPECT_NEAR(fused.pose_2d.y_m, 4.0, 0.01);
  EXPECT_NEAR(fused.pose_2d.yaw_rad, 0.05, 0.01);
}

TEST(FusionEngineUnitTest,
     TwoCameraDisagreementAndUnresolvableSplitsFailClosed) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;

  // 2-camera disagreement MUST still fail closed.
  std::vector<PerCameraFusionInput> two_bad = {
      MakeSimpleCameraInput(0, "k0", "cam0",
                            MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.0)),
      MakeSimpleCameraInput(1, "k1", "cam1",
                            MakePoseFrameResult(cap_ns, 3.0, 4.0, 0.0)),
  };
  const FusionSnapshot f_two = ComputeMultiCameraFusion(
      two_bad, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_two.valid);
  EXPECT_TRUE(f_two.disagreement_alert);

  // 3 cameras all mutually disagreeing -> no clique of size >= 2 -> fail closed.
  std::vector<PerCameraFusionInput> three_bad = {
      MakeSimpleCameraInput(0, "k0", "cam0",
                            MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.0)),
      MakeSimpleCameraInput(1, "k1", "cam1",
                            MakePoseFrameResult(cap_ns, 4.0, 4.0, 0.0)),
      MakeSimpleCameraInput(2, "k2", "cam2",
                            MakePoseFrameResult(cap_ns, 6.0, 4.0, 0.0)),
  };
  const FusionSnapshot f_three = ComputeMultiCameraFusion(
      three_bad, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_three.valid);
  EXPECT_TRUE(f_three.disagreement_alert);

  // 4 cameras split 2 vs 2 across disjoint poses -> ambiguous split -> fail closed.
  std::vector<PerCameraFusionInput> four_split = {
      MakeSimpleCameraInput(0, "k0", "cam0",
                            MakePoseFrameResult(cap_ns, 2.00, 4.0, 0.0)),
      MakeSimpleCameraInput(1, "k1", "cam1",
                            MakePoseFrameResult(cap_ns, 2.02, 4.0, 0.0)),
      MakeSimpleCameraInput(2, "k2", "cam2",
                            MakePoseFrameResult(cap_ns, 7.00, 4.0, 0.0)),
      MakeSimpleCameraInput(3, "k3", "cam3",
                            MakePoseFrameResult(cap_ns, 7.02, 4.0, 0.0)),
  };
  const FusionSnapshot f_split = ComputeMultiCameraFusion(
      four_split, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_split.valid);
  EXPECT_TRUE(f_split.disagreement_alert);

  // 4 cameras: 3 agreeing + 1 outlier -> 3-camera clique wins.
  std::vector<PerCameraFusionInput> four_three_agree = {
      MakeSimpleCameraInput(0, "k0", "cam0",
                            MakePoseFrameResult(cap_ns, 2.00, 4.0, 0.0)),
      MakeSimpleCameraInput(1, "k1", "cam1",
                            MakePoseFrameResult(cap_ns, 2.02, 4.0, 0.0)),
      MakeSimpleCameraInput(2, "k2", "cam2",
                            MakePoseFrameResult(cap_ns, 1.99, 4.01, 0.0)),
      MakeSimpleCameraInput(3, "k3", "cam3",
                            MakePoseFrameResult(cap_ns, 8.00, 1.0, 1.2)),
  };
  const FusionSnapshot f_3of4 = ComputeMultiCameraFusion(
      four_three_agree, empty_layout, kTestThresholdM, kTestThresholdDeg,
      nullptr, vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs,
      kBaseTimeNs);
  ASSERT_TRUE(f_3of4.valid);
  EXPECT_FALSE(f_3of4.disagreement_alert);
  EXPECT_EQ(f_3of4.contributing_cameras.size(), 3u);
  EXPECT_EQ(f_3of4.per_camera_poses[3].exclude_reason, "pose_outlier");

  // 3-camera overlapping tie (A agrees with B, B agrees with C, A disagrees
  // with C): clique with higher total tag count wins cleanly.
  std::vector<PerCameraFusionInput> overlap_tie = {
      MakeSimpleCameraInput(0, "k0", "cam0",
                            MakePoseFrameResult(cap_ns, 2.00, 4.0, 0.0, 4)),
      MakeSimpleCameraInput(1, "k1", "cam1",
                            MakePoseFrameResult(cap_ns, 2.20, 4.0, 0.0, 3)),
      MakeSimpleCameraInput(2, "k2", "cam2",
                            MakePoseFrameResult(cap_ns, 2.40, 4.0, 0.0, 1)),
  };
  const FusionSnapshot f_tie = ComputeMultiCameraFusion(
      overlap_tie, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_tie.valid);
  EXPECT_FALSE(f_tie.disagreement_alert);
  ASSERT_EQ(f_tie.contributing_cameras.size(), 2u);
  EXPECT_EQ(f_tie.contributing_cameras[0], "cam0");
  EXPECT_EQ(f_tie.contributing_cameras[1], "cam1");
  EXPECT_EQ(f_tie.per_camera_poses[2].exclude_reason, "pose_outlier");
}

// ============================================================================
// 5. Joint Solve Parity: kCornerSystematicVarPx2, Mount Uncertainty, Sanity Gates
// ============================================================================

TEST(FusionEngineUnitTest,
     JointSolveAppliesCornerSystematicVarianceAndMountUncertaintyFloor) {
  const auto cam_model = MakeTestCameraModel();
  // Distant wall (~6.0 m away) so 0.15 px corner systematic variance produces
  // measurable XY uncertainty well above kMinFusedXyStdM (0.015 m).
  const FieldLayout layout = MakeWallLayout(
      8.0, {{0.0, 3.6, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.4, 0.90}});
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.20, 0.18, 0.45, 2.0, -2.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.20, -0.18, 0.45, -2.0, -2.0, 0.0);

  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const auto T_robot = MakeFieldRobotPose(2.0, 4.0, 0.0);

  auto make_inputs_with_tiny_cov = [&](double mount_trans_m,
                                       double mount_angle_rad) {
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", layout, cam_model, ext0, T_robot,
                                cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", layout, cam_model, ext1, T_robot,
                                cap_ns),
    };
    // Ultra-tight raw detector corner covariance (0.005 px sigma -> 2.5e-5 px^2)
    // to prove vision::kCornerSystematicVarPx2 (0.45^2 = 0.2025 px^2) is added.
    constexpr double kTinyRawVarPx2 = 2.5e-5;
    for (auto& in : ins) {
      in.mount_translation_std_m = mount_trans_m;
      in.mount_angle_std_rad = mount_angle_rad;
      for (auto& td : in.result.tags) {
        td.has_corner_cov = true;
        for (auto& c : td.corner_cov) {
          c = {kTinyRawVarPx2, 0.0, kTinyRawVarPx2};
        }
      }
    }
    return ins;
  };

  // Zero mount uncertainty isolates corner covariance floor (kSysVar).
  const auto ins_zero_mount = make_inputs_with_tiny_cov(0.0, 0.0);
  ASSERT_GE(ins_zero_mount[0].result.tags.size(), 2u);
  ASSERT_GE(ins_zero_mount[1].result.tags.size(), 2u);
  const FusionSnapshot f_zero_mount = ComputeMultiCameraFusion(
      ins_zero_mount, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_zero_mount.valid);
  // Without vision::kCornerSystematicVarPx2 (at 0.005 px raw sigma), lateral
  // y_std_m at 6 m range collapses to the 0.015 m clamp (~0.0026 m unclamped);
  // with 0.45 px systematic sigma added in quadrature, y_std_m is well above
  // 0.05 m.
  EXPECT_GT(f_zero_mount.y_std_m, 0.05);

  // Non-zero mount uncertainty must propagate into x_std_m, y_std_m, yaw_std_rad
  // in quadrature: var_total = var_vis + (1 / K^2) * sum_c(mt^2 + (r * ma)^2).
  constexpr double kMountTransM = 0.04;
  constexpr double kMountAngleRad = 0.03;
  const auto ins_with_mount =
      make_inputs_with_tiny_cov(kMountTransM, kMountAngleRad);
  const FusionSnapshot f_with_mount = ComputeMultiCameraFusion(
      ins_with_mount, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_with_mount.valid);
  // For K=2 cameras at ~5.8 m range:
  // combined_mount_xy_std = hypot(0.04, 5.8 * 0.03) / sqrt(2) ~= 0.126 m.
  // combined_mount_yaw_std = 0.03 / sqrt(2) ~= 0.0212 rad.
  constexpr double kMinExpectedMountXyStdM = 0.11;
  constexpr double kMinExpectedMountYawStdRad = 0.018;
  EXPECT_GT(f_with_mount.x_std_m,
            std::hypot(f_zero_mount.x_std_m, kMinExpectedMountXyStdM));
  EXPECT_GT(f_with_mount.y_std_m,
            std::hypot(f_zero_mount.y_std_m, kMinExpectedMountXyStdM));
  EXPECT_GT(f_with_mount.yaw_std_rad,
            std::hypot(f_zero_mount.yaw_std_rad, kMinExpectedMountYawStdRad));
}

TEST(FusionEngineUnitTest,
     JointSolveRetainsRealisticLensEdgeTagsAndRejectsCorruptedOutlier) {
  // Wall at ~3.0 m range (realistic FRC scoring/reef distance) where posterior
  // uncertainty sits above the 0.015 m floor and a 0.50 px edge distortion
  // stays well within the 0.45 px / cal-RMS systematic floor (chi2 ~ 5 << 25),
  // whereas under the legacy 0.15 px floor it triggered false outlier rejection
  // (chi2 ~ 42 > 25).
  const FieldLayout layout =
      MakeWallLayout(5.0, {{0.0, 3.6, 0.90}, {0.0, 4.4, 1.05}});
  const auto cam_model = MakeTestCameraModel();
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.20, 0.18, 0.45, 2.0, -2.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.20, -0.18, 0.45, -2.0, -2.0, 0.0);

  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const auto T_robot = MakeFieldRobotPose(2.0, 4.0, 0.0);

  auto make_inputs = [&](double tag_shift_px, double cal_rms_px) {
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "cam-0", layout, cam_model, ext0,
                                T_robot, cap_ns),
        MakeRenderedCameraInput(1, "k1", "cam-1", layout, cam_model, ext1,
                                T_robot, cap_ns),
    };
    // Realistic tight GPU corner covariance (0.04 px sigma -> 0.0016 px^2).
    constexpr double kGpuCornerVarPx2 = 0.04 * 0.04;
    for (auto& in : ins) {
      in.calibration_reproj_error_px = cal_rms_px;
      in.mount_translation_std_m = 0.0;
      in.mount_angle_std_rad = 0.0;
      for (auto& td : in.result.tags) {
        td.has_corner_cov = true;
        for (auto& c : td.corner_cov) {
          c = {kGpuCornerVarPx2, 0.0, kGpuCornerVarPx2};
        }
      }
    }
    // Perturb the 2nd tag on camera 0 to simulate either realistic 0.50 px
    // lens-edge distortion or a 15 px corrupted outlier.
    if (tag_shift_px != 0.0 && ins[0].result.tags.size() >= 2u) {
      for (auto& corner : ins[0].result.tags[1].corners_px) {
        corner[0] += tag_shift_px;
      }
    }
    return ins;
  };

  auto ins_without_tag1 = make_inputs(/*tag_shift_px=*/0.0, 0.0);
  ASSERT_GE(ins_without_tag1[0].result.tags.size(), 2u);
  ASSERT_GE(ins_without_tag1[1].result.tags.size(), 2u);
  ins_without_tag1[0].result.tags.erase(
      ins_without_tag1[0].result.tags.begin() + 1);
  const FusionSnapshot f_without_tag1 = ComputeMultiCameraFusion(
      ins_without_tag1, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_without_tag1.valid);

  // 1. Realistic 0.50 px lens-edge systematic distortion with tight 0.04 px
  //    GPU corner covariance stays well within the 0.45 px / cal-RMS floor:
  //    all 4 tags are retained (measurable pull vs dropping tag 1, tighter
  //    lateral y_std_m than the 3-tag solve, and accurate pose), and higher
  //    calibration RMS (0.70 px) scales posterior uncertainty monotonically.
  const auto ins_default_floor = make_inputs(/*tag_shift_px=*/0.50, 0.0);
  const FusionSnapshot f_default = ComputeMultiCameraFusion(
      ins_default_floor, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_default.valid);
  const double retained_shift_m =
      std::hypot(f_default.pose_2d.x_m - f_without_tag1.pose_2d.x_m,
                 f_default.pose_2d.y_m - f_without_tag1.pose_2d.y_m);
  EXPECT_GT(retained_shift_m, 1e-3)
      << "0.50 px edge-distorted tag was falsely rejected as an outlier";
  EXPECT_LT(std::hypot(f_default.pose_2d.x_m - 2.0, f_default.pose_2d.y_m - 4.0),
            0.05);
  EXPECT_LT(f_default.y_std_m, f_without_tag1.y_std_m);

  const auto ins_fair_cal = make_inputs(/*tag_shift_px=*/0.50, 0.70);
  const FusionSnapshot f_fair_cal = ComputeMultiCameraFusion(
      ins_fair_cal, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_fair_cal.valid);
  EXPECT_GT(f_fair_cal.y_std_m, f_default.y_std_m);

  // 2. A genuinely corrupted tag shifted by 15.0 px is STILL rejected by
  //    solve_multi_camera's outlier gate, leaving the fused pose matching the
  //    clean 3-tag solve.
  const auto ins_corrupt = make_inputs(/*tag_shift_px=*/15.0, 0.0);
  const FusionSnapshot f_corrupt = ComputeMultiCameraFusion(
      ins_corrupt, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_corrupt.valid);
  EXPECT_LT(std::hypot(f_corrupt.pose_2d.x_m - f_without_tag1.pose_2d.x_m,
                       f_corrupt.pose_2d.y_m - f_without_tag1.pose_2d.y_m),
            1e-3);
  EXPECT_NEAR(f_corrupt.y_std_m, f_without_tag1.y_std_m, 1e-4);
}

TEST(FusionEngineUnitTest, JointSolvePostSolveSanityGatesFailClosed) {
  const auto cam_model = MakeTestCameraModel();
  const FieldLayout layout = MakeWallLayout(
      5.0, {{0.0, 3.3, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.7, 0.90}});
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.18, 0.45, 5.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.18, 0.45, -5.0, -5.0, 0.0);
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;

  // Gate 1: Reprojection RMS gate rejects non-rigidly distorted tag corners.
  {
    const auto T_robot = MakeFieldRobotPose(2.0, 4.0, 0.0);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", layout, cam_model, ext0, T_robot,
                                cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", layout, cam_model, ext1, T_robot,
                                cap_ns),
    };
    // Apply a zero-mean alternating vertical corner perturbation orthogonal to
    // rigid projection so the solved pose remains sane near (2.0, 4.0, 0.0)
    // while reproj_rms_px exceeds max_reproj_error_px (3.5 px).
    constexpr double kCornerJitterPx = 6.0;
    for (auto& in : ins) {
      for (auto& td : in.result.tags) {
        td.corners_px[0][1] += kCornerJitterPx;
        td.corners_px[1][1] -= kCornerJitterPx;
        td.corners_px[2][1] += kCornerJitterPx;
        td.corners_px[3][1] -= kCornerJitterPx;
      }
    }

    const FusionSnapshot f_bad_reproj = ComputeMultiCameraFusion(
        ins, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_bad_reproj.valid);

    // Relaxing only max_reproj_error_px proves the reproj gate itself rejected it.
    ins[0].max_reproj_error_px = 50.0;
    ins[1].max_reproj_error_px = 50.0;
    const FusionSnapshot f_relaxed_reproj = ComputeMultiCameraFusion(
        ins, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_TRUE(f_relaxed_reproj.valid);
  }

  // Gate 2: Field-bounds gate rejects a robot solved outside [-margin, L+margin].
  {
    // Wall at x = 2.0 m, robot at x = -1.2 m (outside -0.5 m field margin).
    const FieldLayout edge_layout = MakeWallLayout(
        2.0, {{0.0, 3.3, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.7, 0.90}});
    const auto T_outside = MakeFieldRobotPose(-1.2, 4.0, 0.0);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", edge_layout, cam_model, ext0,
                                T_outside, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", edge_layout, cam_model, ext1,
                                T_outside, cap_ns),
    };
    ASSERT_GE(ins[0].result.tags.size(), 2u);
    ASSERT_GE(ins[1].result.tags.size(), 2u);

    const FusionSnapshot f_oob = ComputeMultiCameraFusion(
        ins, edge_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_oob.valid);

    ins[0].field_margin_m = 2.0;
    ins[1].field_margin_m = 2.0;
    const FusionSnapshot f_in_margin = ComputeMultiCameraFusion(
        ins, edge_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_TRUE(f_in_margin.valid);
  }

  // Gate 3: Airborne Z gate rejects robot solved above max_robot_z_m.
  {
    const auto T_airborne = MakeFieldRobotPose(2.0, 4.0, 0.0, /*z_m=*/0.80);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", layout, cam_model, ext0,
                                T_airborne, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", layout, cam_model, ext1,
                                T_airborne, cap_ns),
    };
    // Use an OrientationPrior (no floor-Z spring) so solve_multi_camera
    // faithfully recovers z = 0.80 m (> 0.35 m max_robot_z_m).
    const auto orient_prior = gpu_apriltags::ImuPrior::make_orientation_prior(
        T_airborne.R, 0.05, 0.05, 0.5);
    const FusionSnapshot f_airborne = ComputeMultiCameraFusion(
        ins, layout, kTestThresholdM, kTestThresholdDeg, &orient_prior,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_airborne.valid);

    ins[0].max_robot_z_m = 1.5;
    ins[1].max_robot_z_m = 1.5;
    const FusionSnapshot f_z_relaxed = ComputeMultiCameraFusion(
        ins, layout, kTestThresholdM, kTestThresholdDeg, &orient_prior,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_TRUE(f_z_relaxed.valid);
  }

  // Gate 4: Excessive tilt gate rejects robot solved past max_robot_tilt_rad.
  {
    // 35 deg roll (~0.61 rad > 0.35 rad max_robot_tilt_rad).
    constexpr double kExcessiveRollRad = 35.0 * vision::kDegToRad;
    gpu_apriltags::SE3 T_tilted = MakeFieldRobotPose(2.0, 4.0, 0.0, 0.0);
    T_tilted.R = gpu_apriltags::exp_so3({kExcessiveRollRad, 0.0, 0.0});
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", layout, cam_model, ext0,
                                T_tilted, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", layout, cam_model, ext1,
                                T_tilted, cap_ns),
    };
    const auto orient_prior = gpu_apriltags::ImuPrior::make_orientation_prior(
        T_tilted.R, 0.05, 0.05, 0.5);
    const FusionSnapshot f_tilted = ComputeMultiCameraFusion(
        ins, layout, kTestThresholdM, kTestThresholdDeg, &orient_prior,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_tilted.valid);

    ins[0].max_robot_tilt_rad = 1.0;
    ins[1].max_robot_tilt_rad = 1.0;
    const FusionSnapshot f_tilt_relaxed = ComputeMultiCameraFusion(
        ins, layout, kTestThresholdM, kTestThresholdDeg, &orient_prior,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_TRUE(f_tilt_relaxed.valid);
  }
}

// ============================================================================
// 6. MegaTag2 Gyro Double-Counting Prevention
// ============================================================================

TEST(FusionEngineUnitTest,
     MegaTag2JointSolveDoesNotDoubleCountTightImuYawPrior) {
  const auto cam_model = MakeTestCameraModel();
  // Single distant tag seen by two closely spaced cameras: visual yaw
  // observability is weak (~0.10+ rad), whereas the IMU prior is very tight
  // (0.02 rad).
  const FieldLayout weak_yaw_layout =
      MakeWallLayout(6.5, {{0.0, 4.0, 0.95}});
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.15, 0.08, 0.45, 0.0, -3.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.15, -0.08, 0.45, 0.0, -3.0, 0.0);

  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const auto T_robot = MakeFieldRobotPose(2.0, 4.0, 0.05);

  std::vector<PerCameraFusionInput> ins = {
      MakeRenderedCameraInput(0, "k0", "c0", weak_yaw_layout, cam_model, ext0,
                              T_robot, cap_ns),
      MakeRenderedCameraInput(1, "k1", "c1", weak_yaw_layout, cam_model, ext1,
                              T_robot, cap_ns),
  };
  ASSERT_EQ(ins[0].result.tags.size(), 1u);
  ASSERT_EQ(ins[1].result.tags.size(), 1u);
  // Zero mount std so yaw_std_rad directly reflects visual vs IMU covariance.
  ins[0].mount_translation_std_m = 0.0;
  ins[0].mount_angle_std_rad = 0.0;
  ins[1].mount_translation_std_m = 0.0;
  ins[1].mount_angle_std_rad = 0.0;

  constexpr double kTightImuYawSigmaRad = 0.02;
  const auto tight_imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
      /*yaw_rad=*/0.05,
      /*sigma_yaw_rad=*/kTightImuYawSigmaRad,
      /*sigma_roll_pitch_rad=*/0.02,
      /*floor_z_m=*/0.0,
      /*sigma_z_m=*/0.03);

  const FusionSnapshot f_vis_only = ComputeMultiCameraFusion(
      ins, weak_yaw_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_vis_only.valid);
  EXPECT_GT(f_vis_only.yaw_std_rad, 0.05);

  const FusionSnapshot f_megatag2 = ComputeMultiCameraFusion(
      ins, weak_yaw_layout, kTestThresholdM, kTestThresholdDeg, &tight_imu,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_megatag2.valid);
  EXPECT_TRUE(std::isfinite(f_megatag2.yaw_std_rad));
  EXPECT_NEAR(f_megatag2.pose_2d.x_m, 2.0, 0.05);
  EXPECT_NEAR(f_megatag2.pose_2d.y_m, 4.0, 0.05);
  // Must NOT be artificially tightened down to the 0.02 rad IMU prior!
  EXPECT_GT(f_megatag2.yaw_std_rad, 3.0 * kTightImuYawSigmaRad);
  EXPECT_GE(f_megatag2.yaw_std_rad, f_vis_only.yaw_std_rad * 0.75);

  // Conversely, when visual yaw IS well-constrained by a wide multi-tag wall
  // seen from two cameras, subtracting the IMU yaw prior recovers the visual
  // yaw stddev cleanly without blowing up to kImuConstrainedFallbackYawStdRad.
  const FieldLayout strong_yaw_layout = MakeWallLayout(
      4.2, {{0.0, 3.0, 0.90}, {0.0, 4.0, 1.05}, {0.0, 5.0, 0.90}});
  std::vector<PerCameraFusionInput> strong_ins = {
      MakeRenderedCameraInput(0, "k0", "c0", strong_yaw_layout, cam_model, ext0,
                              T_robot, cap_ns),
      MakeRenderedCameraInput(1, "k1", "c1", strong_yaw_layout, cam_model, ext1,
                              T_robot, cap_ns),
  };
  strong_ins[0].mount_translation_std_m = 0.0;
  strong_ins[0].mount_angle_std_rad = 0.0;
  strong_ins[1].mount_translation_std_m = 0.0;
  strong_ins[1].mount_angle_std_rad = 0.0;
  const FusionSnapshot f_strong_vis = ComputeMultiCameraFusion(
      strong_ins, strong_yaw_layout, kTestThresholdM, kTestThresholdDeg,
      nullptr, vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs,
      kBaseTimeNs);
  const FusionSnapshot f_strong_imu = ComputeMultiCameraFusion(
      strong_ins, strong_yaw_layout, kTestThresholdM, kTestThresholdDeg,
      &tight_imu, vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs,
      kBaseTimeNs);
  ASSERT_TRUE(f_strong_vis.valid);
  ASSERT_TRUE(f_strong_imu.valid);
  EXPECT_LT(f_strong_imu.yaw_std_rad, 0.15);
  EXPECT_NEAR(f_strong_imu.yaw_std_rad, f_strong_vis.yaw_std_rad, 0.015);
}

TEST(FusionEngineUnitTest,
     MegaTag2SingleCameraSingleTagEmitsConservativeFallbackYawStd) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  FrameResult r = MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.10, /*tag_count=*/1,
                                      /*xy_std_m=*/0.04, /*yaw_std_rad=*/0.02,
                                      "single_tag_low_trust");
  r.pose.used_imu_prior = true;
  r.pose.cov_6x6[5 * 6 + 5] = 0.02 * 0.02;

  std::vector<PerCameraFusionInput> ins = {
      MakeSimpleCameraInput(0, "k0", "front-left", r),
  };
  const auto tight_imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
      0.10, /*sigma_yaw_rad=*/0.02);

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      ins, empty_layout, kTestThresholdM, kTestThresholdDeg, &tight_imu,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  EXPECT_TRUE(std::isfinite(fused.yaw_std_rad));
  EXPECT_GE(fused.yaw_std_rad, kImuConstrainedFallbackYawStdRad);
}

TEST(FusionEngineUnitTest,
     FieldCenter2027BoundsAcceptsNegativeAndRejectsOutsideHalfExtents) {
  const auto cam_model = MakeTestCameraModel();
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.18, 0.45, 5.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.18, 0.45, -5.0, -5.0, 0.0);
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;

  // 1. Negative (x, y) inside [-L/2, +L/2] x [-W/2, +W/2] -> accepted.
  {
    const FieldLayout center_layout = MakeWallLayout(
        -4.0, {{0.0, -0.9, 0.90}, {0.0, -0.3, 1.05}, {0.0, 0.3, 0.90}},
        kTestFieldLengthM, kTestFieldWidthM,
        FieldOriginConvention::kFieldCenter2027, std::numbers::pi);
    const auto T_inside_neg = MakeFieldRobotPose(-6.2, -0.3, 0.0);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", center_layout, cam_model, ext0,
                                T_inside_neg, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", center_layout, cam_model, ext1,
                                T_inside_neg, cap_ns),
    };
    ASSERT_GE(ins[0].result.tags.size(), 2u);
    ASSERT_GE(ins[1].result.tags.size(), 2u);

    const FusionSnapshot fused = ComputeMultiCameraFusion(
        ins, center_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    ASSERT_TRUE(fused.valid);
    EXPECT_NEAR(fused.pose_2d.x_m, -6.2, 0.03);
    EXPECT_NEAR(fused.pose_2d.y_m, -0.3, 0.03);
  }

  // 2. Beyond -(L/2 + margin) = -8.7705 m -> rejected unless margin expanded.
  {
    const FieldLayout neg_edge_layout = MakeWallLayout(
        -6.9, {{0.0, -0.9, 0.90}, {0.0, -0.3, 1.05}, {0.0, 0.3, 0.90}},
        kTestFieldLengthM, kTestFieldWidthM,
        FieldOriginConvention::kFieldCenter2027, std::numbers::pi);
    const auto T_neg_oob = MakeFieldRobotPose(-9.1, -0.3, 0.0);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", neg_edge_layout, cam_model, ext0,
                                T_neg_oob, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", neg_edge_layout, cam_model, ext1,
                                T_neg_oob, cap_ns),
    };
    ASSERT_GE(ins[0].result.tags.size(), 2u);
    ASSERT_GE(ins[1].result.tags.size(), 2u);

    const FusionSnapshot f_oob = ComputeMultiCameraFusion(
        ins, neg_edge_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_oob.valid);

    ins[0].field_margin_m = 1.5;
    ins[1].field_margin_m = 1.5;
    const FusionSnapshot f_relaxed = ComputeMultiCameraFusion(
        ins, neg_edge_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_TRUE(f_relaxed.valid);
  }

  // 3. Beyond +(L/2 + margin) = +8.7705 m -> rejected.
  {
    const FieldLayout pos_edge_layout = MakeWallLayout(
        6.9, {{0.0, -0.6, 0.90}, {0.0, 0.0, 1.05}, {0.0, 0.6, 0.90}},
        kTestFieldLengthM, kTestFieldWidthM,
        FieldOriginConvention::kFieldCenter2027, 0.0);
    const auto T_pos_oob = MakeFieldRobotPose(9.1, 0.0, std::numbers::pi);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", pos_edge_layout, cam_model, ext0,
                                T_pos_oob, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", pos_edge_layout, cam_model, ext1,
                                T_pos_oob, cap_ns),
    };
    ASSERT_GE(ins[0].result.tags.size(), 2u);
    ASSERT_GE(ins[1].result.tags.size(), 2u);

    const FusionSnapshot f_pos_oob = ComputeMultiCameraFusion(
        ins, pos_edge_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_pos_oob.valid);
  }

  // 4. Beyond -(W/2 + margin) = -4.5345 m -> rejected.
  {
    const FieldLayout y_edge_layout = MakeWallLayout(
        -0.8, {{0.0, -5.5, 0.90}, {0.0, -4.9, 1.05}, {0.0, -4.3, 0.90}},
        kTestFieldLengthM, kTestFieldWidthM,
        FieldOriginConvention::kFieldCenter2027, std::numbers::pi);
    const auto T_y_oob = MakeFieldRobotPose(-3.0, -4.9, 0.0);
    std::vector<PerCameraFusionInput> ins = {
        MakeRenderedCameraInput(0, "k0", "c0", y_edge_layout, cam_model, ext0,
                                T_y_oob, cap_ns),
        MakeRenderedCameraInput(1, "k1", "c1", y_edge_layout, cam_model, ext1,
                                T_y_oob, cap_ns),
    };
    ASSERT_GE(ins[0].result.tags.size(), 2u);
    ASSERT_GE(ins[1].result.tags.size(), 2u);

    const FusionSnapshot f_y_oob = ComputeMultiCameraFusion(
        ins, y_edge_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_y_oob.valid);
  }

  // 5. Inverse-variance fallback also honors 2027 center-origin bounds.
  {
    const FieldLayout center_layout = MakeWallLayout(
        -4.0, {{0.0, 0.0, 1.0}}, kTestFieldLengthM, kTestFieldWidthM,
        FieldOriginConvention::kFieldCenter2027, std::numbers::pi);
    const auto r_neg_ok = MakePoseFrameResult(cap_ns, -6.0, -2.0, 0.05);
    std::vector<PerCameraFusionInput> ok_ins = {
        MakeSimpleCameraInput(0, "k0", "c0", r_neg_ok),
        MakeSimpleCameraInput(1, "k1", "c1", r_neg_ok),
    };
    const FusionSnapshot f_ok = ComputeMultiCameraFusion(
        ok_ins, center_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_TRUE(f_ok.valid);

    const auto r_neg_oob = MakePoseFrameResult(cap_ns, -9.1, 0.0, 0.05);
    std::vector<PerCameraFusionInput> oob_ins = {
        MakeSimpleCameraInput(0, "k0", "c0", r_neg_oob),
        MakeSimpleCameraInput(1, "k1", "c1", r_neg_oob),
    };
    const FusionSnapshot f_oob = ComputeMultiCameraFusion(
        oob_ins, center_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
    EXPECT_FALSE(f_oob.valid);
  }
}

TEST(FusionEngineUnitTest,
     MegaTag2InverseVarianceFallbackStripsImuPriorAcrossMixedCameras) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  constexpr double kTightImuYawSigmaRad = 0.02;
  const auto tight_imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
      0.10, /*sigma_yaw_rad=*/kTightImuYawSigmaRad);

  // Case 1: Mix a visual-only multi-tag camera (yaw_std = 0.08 rad) with a
  // single-tag IMU-constrained camera (posterior yaw_std = 0.02 rad).
  // Without per-camera IMU stripping, the single-tag camera's tight gyro prior
  // pulls fused yaw_std_rad down near 0.03 rad (double-counting the gyro).
  FrameResult r_multi = MakePoseFrameResult(
      cap_ns, 2.0, 4.0, 0.10, /*tag_count=*/3, /*xy_std_m=*/0.04,
      /*yaw_std_rad=*/0.08, "multi_tag");
  r_multi.pose.used_imu_prior = false;

  FrameResult r_single_imu = MakePoseFrameResult(
      cap_ns, 2.01, 4.01, 0.10, /*tag_count=*/1, /*xy_std_m=*/0.06,
      /*yaw_std_rad=*/kTightImuYawSigmaRad, "single_tag_low_trust");
  r_single_imu.pose.used_imu_prior = true;
  r_single_imu.pose.cov_6x6[5 * 6 + 5] =
      kTightImuYawSigmaRad * kTightImuYawSigmaRad;

  std::vector<PerCameraFusionInput> mixed = {
      MakeSimpleCameraInput(0, "k0", "cam-multi", r_multi),
      MakeSimpleCameraInput(1, "k1", "cam-single-imu", r_single_imu),
  };
  const FusionSnapshot f_mixed = ComputeMultiCameraFusion(
      mixed, empty_layout, kTestThresholdM, kTestThresholdDeg, &tight_imu,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_mixed.valid);
  EXPECT_EQ(f_mixed.contributing_cameras.size(), 2u);
  EXPECT_GT(f_mixed.yaw_std_rad, 0.075);

  // Case 2: Two multi-tag cameras both solved with the same tight IMU prior
  // (0.02 rad) and weak visual yaw (0.12 rad each). Stripping the IMU prior
  // per camera leaves visual-only yaw_std ~= 0.12 / sqrt(2) ~= 0.085 rad
  // instead of 0.02 / sqrt(2) ~= 0.014 rad.
  constexpr double kVisualYawStdRad = 0.12;
  const double post_yaw_var =
      1.0 / (1.0 / (kTightImuYawSigmaRad * kTightImuYawSigmaRad) +
             1.0 / (kVisualYawStdRad * kVisualYawStdRad));
  const double post_yaw_std = std::sqrt(post_yaw_var);

  FrameResult r_imu0 = MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.10,
                                           /*tag_count=*/2, 0.04, post_yaw_std,
                                           "multi_tag");
  r_imu0.pose.used_imu_prior = true;
  r_imu0.pose.cov_6x6[5 * 6 + 5] = post_yaw_var;

  FrameResult r_imu1 = MakePoseFrameResult(cap_ns, 2.01, 4.0, 0.10,
                                           /*tag_count=*/2, 0.04, post_yaw_std,
                                           "multi_tag");
  r_imu1.pose.used_imu_prior = true;
  r_imu1.pose.cov_6x6[5 * 6 + 5] = post_yaw_var;

  std::vector<PerCameraFusionInput> dual_imu = {
      MakeSimpleCameraInput(0, "k0", "cam-0", r_imu0),
      MakeSimpleCameraInput(1, "k1", "cam-1", r_imu1),
  };
  dual_imu[0].mount_angle_std_rad = 0.0;
  dual_imu[1].mount_angle_std_rad = 0.0;
  const FusionSnapshot f_dual = ComputeMultiCameraFusion(
      dual_imu, empty_layout, kTestThresholdM, kTestThresholdDeg, &tight_imu,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_dual.valid);
  EXPECT_NEAR(f_dual.yaw_std_rad, kVisualYawStdRad / std::sqrt(2.0), 0.01);
}

TEST(FusionEngineUnitTest, JointSolveWeightsMountVarianceByCameraPrecision) {
  const auto cam_model = MakeTestCameraModel();
  const FieldLayout layout = MakeWallLayout(
      5.0, {{0.0, 3.3, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.7, 0.90}});
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.18, 0.45, 5.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.18, 0.45, -5.0, -5.0, 0.0);

  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const auto T_robot = MakeFieldRobotPose(2.0, 4.0, 0.0);

  // Camera 0 dominates positional precision (xy_std = 0.02 m, multi-tag) and has
  // large mount translation uncertainty (0.12 m). Camera 1 has very low
  // precision (xy_std = 0.80 m) and zero mount uncertainty. Precision-weighted
  // mount variance yields ~0.12 m (not equal-weight 0.12 / 2 = 0.06 m).
  std::vector<PerCameraFusionInput> ins = {
      MakeRenderedCameraInput(0, "k0", "c0", layout, cam_model, ext0, T_robot,
                              cap_ns, /*xy_std_m=*/0.02, /*yaw_std_rad=*/0.02),
      MakeRenderedCameraInput(1, "k1", "c1", layout, cam_model, ext1, T_robot,
                              cap_ns, /*xy_std_m=*/0.80, /*yaw_std_rad=*/0.50),
  };
  ASSERT_GE(ins[0].result.tags.size(), 2u);
  ASSERT_GE(ins[1].result.tags.size(), 2u);
  ins[0].mount_translation_std_m = 0.12;
  ins[0].mount_angle_std_rad = 0.0;
  ins[1].mount_translation_std_m = 0.0;
  ins[1].mount_angle_std_rad = 0.0;

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      ins, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  EXPECT_GT(fused.x_std_m, 0.11);
  EXPECT_GT(fused.y_std_m, 0.11);
}

TEST(FusionEngineUnitTest,
     SingleCameraValidatesStddevFinitenessFloorsAndPropagatesCovXy) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;

  // Non-finite, negative, and sub-floor stddevs must be sanitized to finite
  // positive floors, and non-finite cov_xy must become 0.0.
  FrameResult r_bad = MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.10, 2, 0.05, 0.03);
  r_bad.pose.x_std_m = std::numeric_limits<double>::quiet_NaN();
  r_bad.pose.y_std_m = 0.001;
  r_bad.pose.yaw_std_rad = -0.5;
  r_bad.pose.cov_6x6[0 * 6 + 1] = std::numeric_limits<double>::infinity();

  const FusionSnapshot f_sanitized = ComputeMultiCameraFusion(
      {MakeSimpleCameraInput(0, "k0", "cam-0", r_bad)}, empty_layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_sanitized.valid);
  EXPECT_TRUE(std::isfinite(f_sanitized.x_std_m));
  EXPECT_TRUE(std::isfinite(f_sanitized.y_std_m));
  EXPECT_TRUE(std::isfinite(f_sanitized.yaw_std_rad));
  EXPECT_GE(f_sanitized.x_std_m, 0.015);
  EXPECT_GE(f_sanitized.y_std_m, 0.015);
  EXPECT_GE(f_sanitized.yaw_std_rad, 0.01);
  EXPECT_DOUBLE_EQ(f_sanitized.cov_xy_m2, 0.0);

  // Valid cov_xy_m2 must propagate from cov_6x6[0*6+1].
  FrameResult r_good =
      MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.10, 2, 0.05, 0.03);
  r_good.pose.y_std_m = 0.04;
  r_good.pose.cov_6x6[0 * 6 + 1] = 0.0012;

  const FusionSnapshot f_cov = ComputeMultiCameraFusion(
      {MakeSimpleCameraInput(0, "k0", "cam-0", r_good)}, empty_layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_cov.valid);
  EXPECT_DOUBLE_EQ(f_cov.cov_xy_m2, 0.0012);
}

TEST(FusionEngineUnitTest,
     SingleTagTrustScaleShiftsFusedPoseAndSanitizesInvalidValues) {
  FieldLayout empty_layout;
  const int64_t t_multi_ns = kBaseTimeNs - 20LL * vision::kNsPerMs;
  const int64_t t_single_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;

  auto run_with_scale = [&](double single_tag_scale) -> FusionSnapshot {
    const FrameResult r_multi = MakePoseFrameResult(
        t_multi_ns, /*x_m=*/2.00, /*y_m=*/4.00, /*yaw_rad=*/0.0,
        /*tag_count=*/2, /*xy_std_m=*/0.05, /*yaw_std_rad=*/0.04, "multi_tag");
    const FrameResult r_single = MakePoseFrameResult(
        t_single_ns, /*x_m=*/2.20, /*y_m=*/4.00, /*yaw_rad=*/0.0,
        /*tag_count=*/1, /*xy_std_m=*/0.05, /*yaw_std_rad=*/0.04,
        "single_tag_low_trust");
    PerCameraFusionInput in_multi =
        MakeSimpleCameraInput(0, "k-multi", "cam-multi", r_multi);
    PerCameraFusionInput in_single =
        MakeSimpleCameraInput(1, "k-single", "cam-single", r_single);
    in_single.single_tag_trust_scale = single_tag_scale;
    return ComputeMultiCameraFusion(
        {in_multi, in_single}, empty_layout, kTestThresholdM, kTestThresholdDeg,
        nullptr, vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs,
        kBaseTimeNs);
  };

  constexpr double kLowScale = vision::kMinSingleTagTrustScale;        // 0.05
  constexpr double kDefaultScale = vision::kDefaultSingleTagTrustScale;  // 0.35
  constexpr double kHighScale = vision::kMaxSingleTagTrustScale;       // 1.00

  const FusionSnapshot f_low = run_with_scale(kLowScale);
  const FusionSnapshot f_default = run_with_scale(kDefaultScale);
  const FusionSnapshot f_high = run_with_scale(kHighScale);

  ASSERT_TRUE(f_low.valid);
  ASSERT_TRUE(f_default.valid);
  ASSERT_TRUE(f_high.valid);

  // Equal per-camera xy_std means fused X = (1.0 * 2.00 + scale * 2.20) / (1.0 + scale).
  EXPECT_NEAR(f_low.pose_2d.x_m, (2.00 + kLowScale * 2.20) / (1.0 + kLowScale),
              1e-6);
  EXPECT_NEAR(f_default.pose_2d.x_m,
              (2.00 + kDefaultScale * 2.20) / (1.0 + kDefaultScale), 1e-6);
  EXPECT_NEAR(f_high.pose_2d.x_m,
              (2.00 + kHighScale * 2.20) / (1.0 + kHighScale), 1e-6);
  EXPECT_LT(f_low.pose_2d.x_m, f_default.pose_2d.x_m);
  EXPECT_LT(f_default.pose_2d.x_m, f_high.pose_2d.x_m);

  // Weighted fusion timestamp also reflects per-camera single_tag_trust_scale.
  EXPECT_LT(f_low.timestamp_ns, f_default.timestamp_ns);
  EXPECT_LT(f_default.timestamp_ns, f_high.timestamp_ns);

  // Non-finite and out-of-range scales fall back cleanly to kDefaultSingleTagTrustScale.
  for (double bad_scale : {
           std::numeric_limits<double>::quiet_NaN(),
           std::numeric_limits<double>::infinity(),
           -0.25,
           0.0,
           0.01,
           1.5,
       }) {
    const FusionSnapshot f_bad = run_with_scale(bad_scale);
    ASSERT_TRUE(f_bad.valid);
    EXPECT_NEAR(f_bad.pose_2d.x_m, f_default.pose_2d.x_m, 1e-9);
    EXPECT_EQ(f_bad.timestamp_ns, f_default.timestamp_ns);
  }

  // `single_tag_rejected` must always fail closed out of fusion with an
  // explicit exclude_reason even if `pose.valid` were set.
  FrameResult r_rej = MakePoseFrameResult(
      t_single_ns, 2.20, 4.00, 0.0, 1, 0.05, 0.04, "single_tag_rejected");
  PerCameraFusionInput in_rej =
      MakeSimpleCameraInput(1, "k-rej", "cam-rej", r_rej);
  const FusionSnapshot f_rej = ComputeMultiCameraFusion(
      {in_rej}, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_rej.valid);
  ASSERT_EQ(f_rej.per_camera_poses.size(), 1u);
  EXPECT_FALSE(f_rej.per_camera_poses[0].included_in_fusion);
  EXPECT_EQ(f_rej.per_camera_poses[0].exclude_reason, "single_tag_rejected");
}

TEST(CameraQuarantineTest, ThreeCamerasLatchAfter15BadFramesAndResetOnAgreement) {
  CameraQuarantineMonitor mon;

  // 1. 14 consecutive bad frames on cam-c do NOT latch quarantine, and
  //    duplicate sequence numbers on the same frame do NOT double-count.
  for (uint64_t seq = 1; seq <= 14; ++seq) {
    const std::vector<QuarantineCameraSample> samples = {
        {"cam-a", Pose2d{2.00, 3.00, 0.10}, seq, true},
        {"cam-b", Pose2d{2.02, 2.99, 0.11}, seq, true},
        {"cam-c", Pose2d{2.25, 3.00, 0.10}, seq, true},  // +0.24 m > 0.15 m
    };
    EXPECT_TRUE(mon.Update(samples).empty());
    // Re-evaluating the exact same frame sequence must be a no-op.
    EXPECT_TRUE(mon.Update(samples).empty());
    EXPECT_FALSE(mon.IsQuarantined("cam-c"));
  }
  EXPECT_EQ(mon.GetState("cam-c").consecutive_bad_frames, 14u);

  // 2. One agreeing frame resets cam-c's streak back to 0.
  EXPECT_TRUE(mon.Update({
      {"cam-a", Pose2d{2.00, 3.00, 0.10}, 15, true},
      {"cam-b", Pose2d{2.02, 2.99, 0.11}, 15, true},
      {"cam-c", Pose2d{2.01, 3.01, 0.10}, 15, true},
  }).empty());
  EXPECT_EQ(mon.GetState("cam-c").consecutive_bad_frames, 0u);
  EXPECT_FALSE(mon.IsQuarantined("cam-c"));

  // 3. 15 consecutive bad frames latch quarantine with reason + EWMA residual.
  std::vector<std::string> newly;
  for (uint64_t i = 1; i <= kQuarantineMinConsecutiveFrames; ++i) {
    const uint64_t seq = 100 + i;
    newly = mon.Update({
        {"cam-a", Pose2d{2.00, 3.00, 0.10}, seq, true},
        {"cam-b", Pose2d{2.02, 2.99, 0.11}, seq, true},
        {"cam-c", Pose2d{2.25, 3.00, 0.10 + 7.0 * vision::kDegToRad}, seq,
         true},
    });
    if (i < kQuarantineMinConsecutiveFrames) {
      EXPECT_TRUE(newly.empty());
      EXPECT_FALSE(mon.IsQuarantined("cam-c"));
    }
  }
  ASSERT_EQ(newly.size(), 1u);
  EXPECT_EQ(newly[0], "cam-c");
  EXPECT_TRUE(mon.IsQuarantined("cam-c"));
  EXPECT_FALSE(mon.IsQuarantined("cam-a"));
  EXPECT_FALSE(mon.IsQuarantined("cam-b"));
  const auto st = mon.GetState("cam-c");
  EXPECT_EQ(st.reason, "sustained_pose_bias");
  EXPECT_GT(st.ewma_residual_m, kQuarantineResidualThresholdM);
  EXPECT_GT(st.ewma_residual_deg, kQuarantineResidualThresholdDeg);

  // 4. Latched quarantine persists even if cam-c agrees again until Clear().
  EXPECT_TRUE(mon.Update({
      {"cam-a", Pose2d{2.00, 3.00, 0.10}, 200, true},
      {"cam-b", Pose2d{2.02, 2.99, 0.11}, 200, true},
      {"cam-c", Pose2d{2.01, 3.00, 0.10}, 200, true},
  }).empty());
  EXPECT_TRUE(mon.IsQuarantined("cam-c"));

  EXPECT_TRUE(mon.Clear("cam-c"));
  EXPECT_FALSE(mon.IsQuarantined("cam-c"));
  EXPECT_EQ(mon.GetState("cam-c").consecutive_bad_frames, 0u);
}

TEST(CameraQuarantineTest,
     TwoCamerasFailClosedWithoutGyroAndDisambiguateWithAlignedGyro) {
  CameraQuarantineMonitor mon;

  // Without aligned gyro, 2 disagreeing cameras MUST NEVER latch quarantine.
  for (uint64_t seq = 1; seq <= 30; ++seq) {
    const auto newly = mon.Update(
        {
            {"cam-a", Pose2d{2.00, 3.00, 0.0}, seq, true},
            {"cam-b", Pose2d{2.40, 3.00, 12.0 * vision::kDegToRad}, seq, true},
        },
        std::nullopt);
    EXPECT_TRUE(newly.empty());
  }
  EXPECT_FALSE(mon.IsQuarantined("cam-a"));
  EXPECT_FALSE(mon.IsQuarantined("cam-b"));

  // Tied 2-vs-2 clusters MUST also fail closed (never pick a random pair).
  for (uint64_t seq = 40; seq <= 70; ++seq) {
    const auto newly = mon.Update({
        {"cam-a", Pose2d{1.00, 1.00, 0.0}, seq, true},
        {"cam-b", Pose2d{1.02, 1.01, 0.0}, seq, true},
        {"cam-c", Pose2d{2.50, 1.00, 0.0}, seq, true},
        {"cam-d", Pose2d{2.52, 1.01, 0.0}, seq, true},
    });
    EXPECT_TRUE(newly.empty());
  }
  EXPECT_FALSE(mon.IsQuarantined("cam-a"));
  EXPECT_FALSE(mon.IsQuarantined("cam-c"));

  // With field-aligned gyro matching cam-a (<= 2 deg) and disagreeing with
  // cam-b (>= 6 deg), cam-b latches after 15 frames while cam-a stays clean.
  std::vector<std::string> newly;
  for (uint64_t i = 1; i <= kQuarantineMinConsecutiveFrames; ++i) {
    const uint64_t seq = 100 + i;
    newly = mon.Update(
        {
            {"cam-a", Pose2d{2.00, 3.00, 1.0 * vision::kDegToRad}, seq, true},
            {"cam-b", Pose2d{2.35, 3.00, 10.0 * vision::kDegToRad}, seq, true},
        },
        /*aligned_gyro_yaw_rad=*/0.0);
  }
  ASSERT_EQ(newly.size(), 1u);
  EXPECT_EQ(newly[0], "cam-b");
  EXPECT_TRUE(mon.IsQuarantined("cam-b"));
  EXPECT_FALSE(mon.IsQuarantined("cam-a"));
}

TEST(CameraQuarantineTest,
     FusionEngineExcludesQuarantinedCameraFromPairingAndOutput) {
  const FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10'000'000LL;
  const FrameResult r_a = MakePoseFrameResult(cap_ns, 2.00, 3.00, 0.0, 2);
  const FrameResult r_b = MakePoseFrameResult(cap_ns, 2.02, 3.00, 0.0, 2);
  const FrameResult r_q = MakePoseFrameResult(cap_ns, 8.00, 3.00, 0.5, 2);

  PerCameraFusionInput in_a = MakeSimpleCameraInput(0, "k-a", "cam-a", r_a);
  PerCameraFusionInput in_b = MakeSimpleCameraInput(1, "k-b", "cam-b", r_b);
  PerCameraFusionInput in_q = MakeSimpleCameraInput(2, "k-q", "cam-q", r_q);
  in_q.pre_exclude_reason = "quarantined";

  const SynchronizedSelection synced = SelectSynchronizedCameraFrames(
      {in_a, in_b, in_q}, {{r_a}, {r_b}, {r_q}}, kBaseTimeNs,
      vision::kStaleFrameThresholdMs, 50'000'000LL);
  ASSERT_EQ(synced.inputs.size(), 3u);
  EXPECT_EQ(synced.inputs[2].pre_exclude_reason, "quarantined");

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      synced.inputs, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  EXPECT_NEAR(fused.pose_2d.x_m, 2.01, 0.02);
  ASSERT_EQ(fused.quarantined_cameras.size(), 1u);
  EXPECT_EQ(fused.quarantined_cameras[0], "cam-q");
  ASSERT_EQ(fused.quarantined_camera_keys.size(), 1u);
  EXPECT_EQ(fused.quarantined_camera_keys[0], "k-q");
  ASSERT_EQ(fused.per_camera_poses.size(), 3u);
  EXPECT_FALSE(fused.per_camera_poses[2].included_in_fusion);
  EXPECT_EQ(fused.per_camera_poses[2].exclude_reason, "quarantined");

  const auto fj = ToJson(fused);
  ASSERT_TRUE(fj.contains("quarantined_cameras"));
  ASSERT_TRUE(fj.contains("quarantined_camera_keys"));
  EXPECT_EQ(fj["quarantined_cameras"], nlohmann::json::array({"cam-q"}));
  EXPECT_EQ(fj["quarantined_camera_keys"], nlohmann::json::array({"k-q"}));
  ASSERT_TRUE(fj.contains("fusion_hz"));
  ASSERT_TRUE(fj.contains("fusion_compute_us"));
  ASSERT_TRUE(fj.contains("capture_to_fusion_ms"));
}

TEST(FusionEngineUnitTest,
     SingleCameraEnforcesPoseSanityGatesAndMountTranslationUncertainty) {
  const FieldLayout layout = MakeDefaultDemoFieldLayout();
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;

  auto make_single = [&](double x_m, double y_m, double z_m, double tilt_deg,
                         double reproj_px,
                         double mount_trans_m) -> PerCameraFusionInput {
    FrameResult r = MakePoseFrameResult(cap_ns, x_m, y_m, /*yaw_rad=*/0.0,
                                        /*tag_count=*/2, /*xy_std_m=*/0.04,
                                        /*yaw_std_rad=*/0.03);
    gpu_apriltags::SE3 T = MakeFieldRobotPose(x_m, y_m, 0.0, z_m);
    if (tilt_deg != 0.0) {
      const gpu_apriltags::Mat3 R_pitch = gpu_apriltags::exp_so3(
          gpu_apriltags::Vec3{0.0, tilt_deg * vision::kDegToRad, 0.0});
      T.R = gpu_apriltags::mat3_mul(T.R, R_pitch);
    }
    r.pose.pose_3d = Pose3d::FromSE3(T);
    r.pose.pose_2d = r.pose.pose_3d.ToPose2d();
    r.pose.reproj_rms_px = reproj_px;
    PerCameraFusionInput in = MakeSimpleCameraInput(0, "k0", "cam-0", r);
    in.mount_translation_std_m = mount_trans_m;
    in.field_margin_m = 0.5;
    in.max_robot_z_m = 0.5;
    in.max_robot_tilt_rad = 25.0 * vision::kDegToRad;
    in.max_reproj_error_px = 4.0;
    return in;
  };

  // 1. Valid on-field level pose succeeds and folds mount_translation_std_m in
  //    quadrature into x_std_m and y_std_m.
  constexpr double kMountTransM = 0.06;
  const FusionSnapshot f_ok = ComputeMultiCameraFusion(
      {make_single(4.0, 3.0, 0.05, 0.0, 1.2, kMountTransM)}, layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(f_ok.valid);
  EXPECT_NEAR(f_ok.x_std_m, std::hypot(0.04, kMountTransM), 1e-9);
  EXPECT_NEAR(f_ok.y_std_m, std::hypot(0.04, kMountTransM), 1e-9);

  // 2. Airborne Z > max_robot_z_m must fail closed even for a single camera.
  const FusionSnapshot f_airborne = ComputeMultiCameraFusion(
      {make_single(4.0, 3.0, 1.20, 0.0, 1.2, kMountTransM)}, layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_airborne.valid);

  // 3. Out-of-field XY beyond field_margin_m must fail closed.
  const FusionSnapshot f_oob = ComputeMultiCameraFusion(
      {make_single(-2.5, 3.0, 0.0, 0.0, 1.2, kMountTransM)}, layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_oob.valid);

  // 4. Excessive robot tilt > max_robot_tilt_rad must fail closed.
  const FusionSnapshot f_tilted = ComputeMultiCameraFusion(
      {make_single(4.0, 3.0, 0.0, 45.0, 1.2, kMountTransM)}, layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_tilted.valid);

  // 5. Excessive reprojection RMS > max_reproj_error_px must fail closed.
  const FusionSnapshot f_reproj = ComputeMultiCameraFusion(
      {make_single(4.0, 3.0, 0.0, 0.0, 8.5, kMountTransM)}, layout,
      kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_FALSE(f_reproj.valid);
}

TEST(FusionEngineUnitTest,
     ChassisVelocitySe2SkewCompensationReducesSprintErrorAndSpreadInflation) {
  const FieldLayout layout = MakeDefaultDemoFieldLayout();
  const auto cam_model = MakeTestCameraModel();
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.15, 0.45, 0.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.15, 0.45, 0.0, -5.0, 0.0);

  // Robot sprints forward at vx = 4.0 m/s with 10 ms shutter skew between
  // Camera 0 (t0) and Camera 1 (t1 = t0 + 10 ms) -> 4.0 cm real motion skew.
  // Give Camera 0 higher nominal precision weight so t_ref is near t0 (making
  // uncompensated joint fusion pull noticeably away from the true pose at t_ref).
  constexpr double kVxMps = 4.0;
  constexpr int64_t kSkewNs = 10LL * vision::kNsPerMs;
  const int64_t t0_ns = kBaseTimeNs - 20LL * vision::kNsPerMs;
  const int64_t t1_ns = t0_ns + kSkewNs;
  const auto T0 = MakeFieldRobotPose(2.00, 4.00, 0.0);
  const auto T1 = MakeFieldRobotPose(2.00 + kVxMps * 0.010, 4.00, 0.0);

  std::vector<PerCameraFusionInput> ins = {
      MakeRenderedCameraInput(0, "k0", "cam-0", layout, cam_model, ext0, T0,
                              t0_ns, /*xy_std_m=*/0.02, /*yaw_std_rad=*/0.02),
      MakeRenderedCameraInput(1, "k1", "cam-1", layout, cam_model, ext1, T1,
                              t1_ns, /*xy_std_m=*/0.06, /*yaw_std_rad=*/0.04),
  };
  ASSERT_GE(ins[0].result.tags.size(), 2u);
  ASSERT_GE(ins[1].result.tags.size(), 2u);
  ins[0].mount_translation_std_m = 0.0;
  ins[0].mount_angle_std_rad = 0.0;
  ins[1].mount_translation_std_m = 0.0;
  ins[1].mount_angle_std_rad = 0.0;

  ChassisVelocityHistoryBuffer vel_buf;
  vel_buf.AddSample(t0_ns - 5LL * vision::kNsPerMs, kVxMps, 0.0, 0.0);
  vel_buf.AddSample(t1_ns + 5LL * vision::kNsPerMs, kVxMps, 0.0, 0.0);

  const FusionSnapshot uncomp = ComputeMultiCameraFusion(
      ins, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs,
      nullptr, nullptr);
  ASSERT_TRUE(uncomp.valid);

  const FusionSnapshot comp = ComputeMultiCameraFusion(
      ins, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs,
      nullptr, &vel_buf);
  ASSERT_TRUE(comp.valid);

  // Ground-truth robot X at the exact fusion reference timestamp `t_ref`.
  const double dt_ref_s =
      static_cast<double>(comp.timestamp_ns - t0_ns) * vision::kSecondsPerNs;
  const double true_ref_x_m = 2.00 + kVxMps * dt_ref_s;
  const double true_ref_y_m = 4.00;

  const double uncomp_err_m =
      std::hypot(uncomp.pose_2d.x_m - true_ref_x_m,
                 uncomp.pose_2d.y_m - true_ref_y_m);
  const double comp_err_m =
      std::hypot(comp.pose_2d.x_m - true_ref_x_m,
                 comp.pose_2d.y_m - true_ref_y_m);

  // Uncompensated pairwise disagreement reflects the full ~4 cm shutter skew;
  // compensated disagreement collapses to < 2 mm and fused pose error < 5 mm!
  EXPECT_GT(uncomp.max_disagreement_m, 0.035);
  EXPECT_LT(comp.max_disagreement_m, 0.002);
  EXPECT_LT(comp_err_m, 0.005)
      << "Expected SE(2) velocity-compensated pose error < 5 mm (got "
      << comp_err_m << " m vs uncompensated " << uncomp_err_m << " m)";
  EXPECT_LT(comp_err_m, uncomp_err_m);
  // Active XY velocity compensation replaces blind 4.0 m/s spread inflation
  // with the smaller residual uncertainty.
  EXPECT_LT(comp.x_std_m, uncomp.x_std_m);
  EXPECT_LT(comp.y_std_m, uncomp.y_std_m);

  // Verify combined gyro + chassis velocity: gyro delta_yaw_rad governs
  // rotation while chassis velocity governs (dx, dy) during simultaneous sprint
  // and turn!
  constexpr double kVyMps = 1.0;
  constexpr double kOmegaRadS = 2.0;
  const double dt_s = static_cast<double>(kSkewNs) * vision::kSecondsPerNs;
  ChassisVelocityHistoryBuffer turn_vel;
  turn_vel.AddSample(t0_ns - 5LL * vision::kNsPerMs, kVxMps, kVyMps, kOmegaRadS);
  turn_vel.AddSample(t1_ns + 5LL * vision::kNsPerMs, kVxMps, kVyMps, kOmegaRadS);
  const auto true_disp_01 = turn_vel.IntegrateDisplacement(t0_ns, t1_ns);
  ASSERT_TRUE(true_disp_01.has_value());
  const gpu_apriltags::SE3 T_01{
      gpu_apriltags::exp_so3(
          gpu_apriltags::Vec3{0.0, 0.0, true_disp_01->dyaw_rad}),
      gpu_apriltags::Vec3{true_disp_01->dx_m, true_disp_01->dy_m, 0.0}};
  const gpu_apriltags::SE3 T1_turn = T0.compose(T_01);

  std::vector<PerCameraFusionInput> turn_ins = {
      MakeRenderedCameraInput(0, "k0", "cam-0", layout, cam_model, ext0, T0,
                              t0_ns, /*xy_std_m=*/0.02, /*yaw_std_rad=*/0.02),
      MakeRenderedCameraInput(1, "k1", "cam-1", layout, cam_model, ext1,
                              T1_turn, t1_ns, /*xy_std_m=*/0.06,
                              /*yaw_std_rad=*/0.04),
  };
  GyroHistoryBuffer gyro_buf;
  gyro_buf.AddSample(t0_ns, 0.0, kOmegaRadS);
  gyro_buf.AddSample(t1_ns, kOmegaRadS * dt_s, kOmegaRadS);

  const FusionSnapshot comp_turn = ComputeMultiCameraFusion(
      turn_ins, layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs,
      &gyro_buf, &turn_vel);
  ASSERT_TRUE(comp_turn.valid);
  const auto true_disp_0ref =
      turn_vel.IntegrateDisplacement(t0_ns, comp_turn.timestamp_ns);
  ASSERT_TRUE(true_disp_0ref.has_value());
  const gpu_apriltags::SE3 T_ref_true = T0.compose(gpu_apriltags::SE3{
      gpu_apriltags::exp_so3(
          gpu_apriltags::Vec3{0.0, 0.0, true_disp_0ref->dyaw_rad}),
      gpu_apriltags::Vec3{true_disp_0ref->dx_m, true_disp_0ref->dy_m, 0.0}});
  const Pose2d p_ref_true = Pose3d::FromSE3(T_ref_true).ToPose2d();
  EXPECT_LT(comp_turn.max_disagreement_m, 0.003);
  EXPECT_LT(comp_turn.max_disagreement_deg, 0.25);
  EXPECT_LT(std::hypot(comp_turn.pose_2d.x_m - p_ref_true.x_m,
                       comp_turn.pose_2d.y_m - p_ref_true.y_m),
            0.005);
  EXPECT_NEAR(comp_turn.pose_2d.yaw_rad, p_ref_true.yaw_rad, 0.005);
}

TEST(CameraQuarantineHardeningTest,
     MotionStaggerFailClosedPerCameraGyroDeduplicationAndResetStreak) {
  // 1. 3 cameras driving at 4 m/s with an uncompensated 45 ms phase stagger
  //    (0.18 m > 0.15 m threshold) MUST fail closed instead of falsely
  //    quarantining the lagging healthy camera!
  CameraQuarantineMonitor mon_motion;
  for (uint64_t seq = 1; seq <= 25; ++seq) {
    const int64_t t0 = static_cast<int64_t>(seq) * 100LL * vision::kNsPerMs;
    const std::vector<QuarantineCameraSample> samples = {
        QuarantineCameraSample{
            .stable_key = "cam-a",
            .pose_2d = Pose2d{2.0 + 0.04 * static_cast<double>(seq), 1.0, 0.0},
            .sequence_number = seq,
            .valid = true,
            .capture_time_ns = t0,
            .motion_compensated = false,
        },
        QuarantineCameraSample{
            .stable_key = "cam-b",
            .pose_2d = Pose2d{2.0 + 0.04 * static_cast<double>(seq), 1.0, 0.0},
            .sequence_number = seq,
            .valid = true,
            .capture_time_ns = t0,
            .motion_compensated = false,
        },
        QuarantineCameraSample{
            .stable_key = "cam-slow",
            .pose_2d =
                Pose2d{2.0 + 0.04 * static_cast<double>(seq) - 0.18, 1.0, 0.0},
            .sequence_number = seq,
            .valid = true,
            .capture_time_ns = t0 - 45LL * vision::kNsPerMs,
            .motion_compensated = false,
        },
    };
    EXPECT_TRUE(mon_motion.Update(samples).empty());
  }
  EXPECT_FALSE(mon_motion.IsQuarantined("cam-slow"));

  // 2. 2 cameras spinning at 200 deg/s with 20 ms stagger: comparing each
  //    camera against its OWN timestamp-aligned gyro yaw must NOT falsely
  //    quarantine the lagging camera even though |yaw_a - yaw_b| = 4.0+ deg.
  CameraQuarantineMonitor mon_spin;
  for (uint64_t seq = 1; seq <= 25; ++seq) {
    const int64_t t_a = static_cast<int64_t>(seq) * 50LL * vision::kNsPerMs;
    const int64_t t_b = t_a - 20LL * vision::kNsPerMs;
    const double yaw_a = 0.50;
    const double yaw_b = yaw_a - (4.5 * vision::kDegToRad);
    const std::vector<QuarantineCameraSample> samples = {
        QuarantineCameraSample{
            .stable_key = "cam-a",
            .pose_2d = Pose2d{3.0, 2.0, yaw_a},
            .sequence_number = seq,
            .valid = true,
            .capture_time_ns = t_a,
            .aligned_gyro_yaw_rad = yaw_a,
            .motion_compensated = true,
        },
        QuarantineCameraSample{
            .stable_key = "cam-b",
            .pose_2d = Pose2d{3.0, 2.0, yaw_b},
            .sequence_number = seq,
            .valid = true,
            .capture_time_ns = t_b,
            .aligned_gyro_yaw_rad = yaw_b,
            .motion_compensated = true,
        },
    };
    EXPECT_TRUE(mon_spin.Update(samples, yaw_a).empty());
  }
  EXPECT_FALSE(mon_spin.IsQuarantined("cam-a"));
  EXPECT_FALSE(mon_spin.IsQuarantined("cam-b"));

  // 3. Duplicate stable_key in input samples is deduplicated (cannot form a
  //    spurious 2-camera pair with itself), and ResetStreak() clears pre-drop
  //    bad streak without clearing an already-latched quarantine.
  CameraQuarantineMonitor mon_dup;
  for (uint64_t seq = 1; seq <= 20; ++seq) {
    const std::vector<QuarantineCameraSample> dup_samples = {
        QuarantineCameraSample{"cam-x", Pose2d{1.0, 1.0, 0.0}, seq, true},
        QuarantineCameraSample{"cam-x", Pose2d{5.0, 5.0, 1.0}, seq, true},
    };
    EXPECT_TRUE(mon_dup.Update(dup_samples, 0.0).empty());
  }
  EXPECT_FALSE(mon_dup.IsQuarantined("cam-x"));

  // Build 10 consecutive bad frames (< 15), then ResetStreak() (USB drop), then
  // 10 more bad frames -> still not quarantined (streak was reset to 0).
  for (uint64_t seq = 1; seq <= 10; ++seq) {
    const std::vector<QuarantineCameraSample> samples = {
        QuarantineCameraSample{"cam-ok", Pose2d{2.0, 2.0, 0.0}, seq, true},
        QuarantineCameraSample{
            "cam-bad", Pose2d{2.0, 2.0, 10.0 * vision::kDegToRad}, seq, true},
    };
    EXPECT_TRUE(mon_dup.Update(samples, 0.0).empty());
  }
  EXPECT_EQ(mon_dup.GetState("cam-bad").consecutive_bad_frames, 10u);
  mon_dup.ResetStreak("cam-bad");
  EXPECT_EQ(mon_dup.GetState("cam-bad").consecutive_bad_frames, 0u);
  EXPECT_EQ(mon_dup.GetState("cam-bad").last_evaluated_seq, 0u);
  // Sequence restarts at 1 after USB reconnect -> counted from 1, not skipped.
  for (uint64_t seq = 1; seq <= 14; ++seq) {
    const std::vector<QuarantineCameraSample> samples = {
        QuarantineCameraSample{"cam-ok", Pose2d{2.0, 2.0, 0.0}, seq, true},
        QuarantineCameraSample{
            "cam-bad", Pose2d{2.0, 2.0, 10.0 * vision::kDegToRad}, seq, true},
    };
    EXPECT_TRUE(mon_dup.Update(samples, 0.0).empty());
  }
  EXPECT_FALSE(mon_dup.IsQuarantined("cam-bad"));
  {
    const std::vector<QuarantineCameraSample> samples = {
        QuarantineCameraSample{"cam-ok", Pose2d{2.0, 2.0, 0.0}, 15, true},
        QuarantineCameraSample{
            "cam-bad", Pose2d{2.0, 2.0, 10.0 * vision::kDegToRad}, 15, true},
    };
    const auto newly = mon_dup.Update(samples, 0.0);
    ASSERT_EQ(newly.size(), 1u);
    EXPECT_EQ(newly[0], "cam-bad");
  }
  EXPECT_TRUE(mon_dup.IsQuarantined("cam-bad"));
  // ResetStreak() MUST NOT clear an already-latched quarantine.
  mon_dup.ResetStreak("cam-bad");
  EXPECT_TRUE(mon_dup.IsQuarantined("cam-bad"));
}

TEST(FusionEngineUnitTest,
     MegaTag2SingleCameraStripsImuPriorEvenAfterLiveGyroExpires) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  FrameResult r = MakePoseFrameResult(cap_ns, 2.0, 4.0, 0.10, /*tag_count=*/2,
                                      /*xy_std_m=*/0.03, /*yaw_std_rad=*/0.02,
                                      "multi_tag");
  r.pose.used_imu_prior = true;
  r.pose.cov_6x6[5 * 6 + 5] = 0.02 * 0.02;

  std::vector<PerCameraFusionInput> ins = {
      MakeSimpleCameraInput(0, "k0", "front-left", r),
  };
  // Live gyro prior is nullptr (expired or toggled off AFTER frame was solved):
  // fusion MUST fail closed to conservative fallback yaw stddev rather than
  // re-emitting the tight 0.02 rad IMU-constrained yaw stddev as visual.
  const FusionSnapshot fused = ComputeMultiCameraFusion(
      ins, empty_layout, kTestThresholdM, kTestThresholdDeg,
      /*imu_prior=*/nullptr, vision::kStaleFrameThresholdMs,
      kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  EXPECT_GE(fused.yaw_std_rad, 0.25);
}

TEST(FusionEngineUnitTest,
     FutureTimestampExcludedWithoutHijackingHealthySiblingAndSpreadClamp) {
  FieldLayout empty_layout;
  const int64_t healthy_ts_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  // +2.0 s ahead of reference_now_ns (> 750 ms future lead cap): must be
  // rejected as "future_timestamp" and MUST NOT hijack newest_ts_ns.
  const int64_t future_ts_ns = kBaseTimeNs + 2'000LL * vision::kNsPerMs;
  // +500 ms ahead of reference_now_ns (valid -500 ms latency_offset_ms): must
  // still be accepted.
  const int64_t neg_latency_ts_ns = kBaseTimeNs + 500LL * vision::kNsPerMs;

  FrameResult r_ok = MakePoseFrameResult(healthy_ts_ns, 3.0, 2.0, 0.15, 2,
                                         0.03, 0.02, "multi_tag");
  FrameResult r_future = MakePoseFrameResult(future_ts_ns, 6.0, 5.0, 1.0, 2,
                                             0.03, 0.02, "multi_tag");
  std::vector<PerCameraFusionInput> ins = {
      MakeSimpleCameraInput(0, "k0", "cam-ok", r_ok),
      MakeSimpleCameraInput(1, "k1", "cam-future", r_future),
  };
  const FusionSnapshot fused = ComputeMultiCameraFusion(
      ins, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  ASSERT_EQ(fused.contributing_cameras.size(), 1u);
  EXPECT_EQ(fused.contributing_cameras[0], "cam-ok");
  ASSERT_EQ(fused.per_camera_poses.size(), 2u);
  EXPECT_TRUE(fused.per_camera_poses[0].included_in_fusion);
  EXPECT_FALSE(fused.per_camera_poses[1].included_in_fusion);
  EXPECT_EQ(fused.per_camera_poses[1].exclude_reason, "future_timestamp");
  EXPECT_NEAR(fused.pose_2d.x_m, 3.0, 1e-3);

  // Legitimate -500 ms latency calibration (+500 ms lead) is NOT rejected.
  FrameResult r_neg_lat = MakePoseFrameResult(neg_latency_ts_ns, 3.0, 2.0, 0.15,
                                              2, 0.03, 0.02, "multi_tag");
  std::vector<PerCameraFusionInput> neg_ins = {
      MakeSimpleCameraInput(0, "k0", "cam-neg-lat", r_neg_lat),
  };
  const FusionSnapshot fused_neg_lat = ComputeMultiCameraFusion(
      neg_ins, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  EXPECT_TRUE(fused_neg_lat.valid);
  EXPECT_TRUE(fused_neg_lat.per_camera_poses[0].included_in_fusion);

  // Extreme timestamp spread in ComputeClockSync formats cleanly without UB.
  std::vector<PerCameraFusionInput> huge_spread = {
      MakeSimpleCameraInput(0, "k0", "c0", r_ok),
      MakeSimpleCameraInput(1, "k1", "c1", r_ok),
  };
  huge_spread[0].capture_time_ns = 1LL;
  huge_spread[1].capture_time_ns =
      std::numeric_limits<int64_t>::max() / 2;
  const ClockSyncSnapshot cs =
      ComputeClockSync(huge_spread, true, "host_monotonic", 500.0, 0);
  EXPECT_TRUE(std::isfinite(cs.spread_ms));
  EXPECT_FALSE(cs.warning.empty());
}

TEST(FusionEngineUnitTest,
     SelectSynchronizedFramesSpinDrop4To3To2To1NeverLocksStaleAnchor) {
  // Reproduce 4 -> 3 -> 2 -> 1 camera tag drop during a spin at 30 Hz.
  // Before redesign, SelectSynchronizedCameraFrames maximized matched count
  // across the entire 500 ms stale window, locking onto the 4-camera frame at
  // tick 0 for ~450-500 ms and freezing NT4 publication.
  constexpr int64_t kPeriodNs = 33LL * vision::kNsPerMs;
  const FieldLayout empty_layout;

  std::vector<std::vector<FrameResult>> recent(4);
  auto make_tagless = [](int64_t ts_ns) {
    FrameResult r;
    r.capture_time_ns = ts_ns;
    r.success = true;
    r.pose.valid = false;
    r.pose.tag_count = 0;
    r.pose_trust = "invalid";
    return r;
  };

  for (int tick = 0; tick < 15; ++tick) {
    const int64_t cap_ns = kBaseTimeNs + tick * kPeriodNs;
    const int64_t now_ns = cap_ns + 5LL * vision::kNsPerMs;
    const double yaw = 0.12 * static_cast<double>(tick);

    // Active cameras seeing tags: tick 0 -> 4 cams; 1..5 -> 3 cams;
    // 6..10 -> 2 cams; 11..14 -> 1 cam.
    const size_t active_cams =
        (tick == 0) ? 4u : ((tick <= 5) ? 3u : ((tick <= 10) ? 2u : 1u));

    std::vector<PerCameraFusionInput> latest;
    latest.reserve(4);
    for (size_t ci = 0; ci < 4; ++ci) {
      FrameResult r =
          (ci < active_cams)
              ? MakePoseFrameResult(cap_ns, 2.0 + 0.05 * tick, 4.0, yaw,
                                    /*tag_count=*/2, 0.03, 0.02, "multi_tag")
              : make_tagless(cap_ns);
      recent[ci].push_back(r);
      auto in = MakeSimpleCameraInput(static_cast<uint32_t>(ci),
                                      "cam-" + std::to_string(ci),
                                      "cam-" + std::to_string(ci), r);
      in.frame_period_ms = 33.33;
      latest.push_back(std::move(in));
    }

    const SynchronizedSelection sel = SelectSynchronizedCameraFrames(
        latest, recent, now_ns, vision::kStaleFrameThresholdMs,
        kSyncWindow50MsNs);

    const size_t expected_matched = (active_cams >= 2u) ? active_cams : 0u;
    EXPECT_EQ(sel.matched_count, expected_matched) << "tick=" << tick;
    // Must NEVER freeze on an older anchor: newest_cap_ns tracks current tick!
    EXPECT_EQ(sel.newest_cap_ns, cap_ns) << "tick=" << tick;

    const FusionSnapshot fused = ComputeMultiCameraFusion(
        sel.inputs, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, now_ns);
    ASSERT_TRUE(fused.valid) << "tick=" << tick;
    EXPECT_EQ(fused.contributing_cameras.size(), active_cams) << "tick=" << tick;
    EXPECT_EQ(fused.timestamp_ns, cap_ns) << "tick=" << tick;
    const double capture_to_fusion_ms =
        static_cast<double>(now_ns - fused.timestamp_ns) * vision::kMsPerNs;
    EXPECT_LT(capture_to_fusion_ms, 20.0) << "tick=" << tick;
  }

  // Also verify a stalled/frozen camera (no newer tagless frames at all) cannot
  // lock fusion onto an old 4-camera frame once it ages past the 80 ms recency
  // window.
  std::vector<std::vector<FrameResult>> stall_recent(4);
  const int64_t t0 = kBaseTimeNs;
  for (size_t ci = 0; ci < 4; ++ci) {
    stall_recent[ci].push_back(MakePoseFrameResult(t0, 2.0, 4.0, 0.0));
  }
  const int64_t t_fresh = t0 + 150LL * vision::kNsPerMs;
  const int64_t now_ns = t_fresh + 5LL * vision::kNsPerMs;
  std::vector<PerCameraFusionInput> stall_latest;
  for (size_t ci = 0; ci < 3; ++ci) {
    const FrameResult rf = MakePoseFrameResult(t_fresh, 3.0, 4.0, 0.2);
    stall_recent[ci].push_back(rf);
    auto in = MakeSimpleCameraInput(static_cast<uint32_t>(ci),
                                    "cam-" + std::to_string(ci),
                                    "cam-" + std::to_string(ci), rf);
    in.frame_period_ms = 33.33;
    stall_latest.push_back(std::move(in));
  }
  // cam-3 froze at t0 (still < 500 ms stale threshold, no newer frames).
  {
    auto in = MakeSimpleCameraInput(3, "cam-3", "cam-3", stall_recent[3][0]);
    in.frame_period_ms = 33.33;
    stall_latest.push_back(std::move(in));
  }
  const SynchronizedSelection stall_sel = SelectSynchronizedCameraFrames(
      stall_latest, stall_recent, now_ns, vision::kStaleFrameThresholdMs,
      kSyncWindow50MsNs);
  EXPECT_EQ(stall_sel.matched_count, 3u);
  EXPECT_EQ(stall_sel.newest_cap_ns, t_fresh);
}

TEST(FusionEngineUnitTest,
     StoredImuYawInfoPreventsNegativeFisherStrippingWhenLiveGyroTightens) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  // Simulate AprilTagStage solving with an extrapolated (looser) gyro prior
  // sigma = 0.08 rad (info = 156.25) and visual yaw sigma = 0.06 rad
  // (info = 277.78). Posterior yaw variance = 1 / (156.25 + 277.78).
  constexpr double kAppliedImuSigmaRad = 0.08;
  constexpr double kTrueVisualYawSigmaRad = 0.06;
  const double applied_imu_info = 1.0 / (kAppliedImuSigmaRad * kAppliedImuSigmaRad);
  const double true_vis_info = 1.0 / (kTrueVisualYawSigmaRad * kTrueVisualYawSigmaRad);
  const double post_yaw_var = 1.0 / (applied_imu_info + true_vis_info);

  FrameResult r = MakePoseFrameResult(
      cap_ns, 2.0, 4.0, 0.10, /*tag_count=*/3, /*xy_std_m=*/0.03,
      /*yaw_std_rad=*/std::sqrt(post_yaw_var), "multi_tag");
  r.pose.used_imu_prior = true;
  r.pose.imu_yaw_info_rad_inv2 = applied_imu_info;
  r.pose.cov_6x6[5 * 6 + 5] = post_yaw_var;

  PerCameraFusionInput in = MakeSimpleCameraInput(0, "k0", "front-left", r);
  in.mount_angle_std_rad = 0.0;

  // Later in FusionLoop, a newer gyro sample bracketed the timestamp so live
  // ImuPriorAt() reports a much tighter sigma = 0.02 rad (info = 2500 >>
  // total_yaw_info = 434). Using stored imu_yaw_info_rad_inv2 must recover the
  // exact visual yaw stddev (~0.06 rad) instead of collapsing to 100.0 rad!
  const auto tighter_live_imu =
      gpu_apriltags::ImuPrior::make_planar_floor_heading(
          0.10, /*sigma_yaw_rad=*/0.02);

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      {in}, empty_layout, kTestThresholdM, kTestThresholdDeg, &tighter_live_imu,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  EXPECT_LT(fused.yaw_std_rad, 0.10);
  EXPECT_NEAR(fused.yaw_std_rad, kTrueVisualYawSigmaRad, 1e-4);
}

TEST(FusionEngineUnitTest,
     MultiCameraConsistencyGateRejectsBiasedGyroAtLongRange) {
  const auto cam_model = MakeTestCameraModel();
  // Tags on a wall 7 m ahead of the robot so an ungated 10 deg gyro bias would
  // lever-arm lateral Y by tens of millimeters.
  const FieldLayout wall_layout = MakeWallLayout(
      9.0, {{0.0, 3.2, 0.90}, {0.0, 4.0, 1.05}, {0.0, 4.8, 0.90}});
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.20, 0.45, 5.0, -4.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.20, 0.45, -5.0, -4.0, 0.0);
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  const auto T_true = MakeFieldRobotPose(2.0, 4.0, 0.0);

  std::vector<PerCameraFusionInput> ins = {
      MakeRenderedCameraInput(0, "k0", "front-left", wall_layout, cam_model,
                              ext0, T_true, cap_ns),
      MakeRenderedCameraInput(1, "k1", "front-right", wall_layout, cam_model,
                              ext1, T_true, cap_ns),
  };
  ASSERT_GE(ins[0].result.tags.size(), 2u);
  ASSERT_GE(ins[1].result.tags.size(), 2u);

  // Inject a 12-degree biased tight gyro prior (0.21 rad error >> 3 sigma).
  const auto biased_imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
      /*yaw_rad=*/12.0 * vision::kDegToRad,
      /*sigma_yaw_rad=*/0.015,
      /*sigma_roll_pitch_rad=*/0.02,
      /*floor_z_m=*/0.0,
      /*sigma_z_m=*/0.03);

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      ins, wall_layout, kTestThresholdM, kTestThresholdDeg, &biased_imu,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  // Biased gyro must be gated out: XY and yaw remain faithful to true pose and
  // yaw_std_rad stays honest visual-only (not collapsed to 100 rad).
  EXPECT_NEAR(fused.pose_2d.x_m, 2.0, 0.02);
  EXPECT_NEAR(fused.pose_2d.y_m, 4.0, 0.02);
  EXPECT_NEAR(fused.pose_2d.yaw_rad, 0.0, 0.02);
  EXPECT_LT(fused.yaw_std_rad, 0.15);
}

TEST(FusionEngineUnitTest,
     InterCameraDisagreementInflatesFusedXyAndYawUncertainty) {
  FieldLayout empty_layout;
  const int64_t cap_ns = kBaseTimeNs - 10LL * vision::kNsPerMs;
  // Two cameras disagree by 0.16 m and 4.0 deg (below 0.25 m / 8.0 deg alert
  // threshold), while each reports optimistic 0.02 m / 0.01 rad uncertainty.
  const FrameResult r0 = MakePoseFrameResult(cap_ns, 2.00, 4.00, 0.00, 2, 0.02,
                                             0.01, "multi_tag");
  const FrameResult r1 = MakePoseFrameResult(
      cap_ns, 2.16, 4.00, 4.0 * vision::kDegToRad, 2, 0.02, 0.01, "multi_tag");

  const FusionSnapshot fused = ComputeMultiCameraFusion(
      {MakeSimpleCameraInput(0, "k0", "cam-0", r0),
       MakeSimpleCameraInput(1, "k1", "cam-1", r1)},
      empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, kBaseTimeNs);
  ASSERT_TRUE(fused.valid);
  EXPECT_FALSE(fused.disagreement_alert);
  EXPECT_NEAR(fused.max_disagreement_m, 0.16, 1e-6);
  EXPECT_GE(fused.x_std_m, 0.079);
  EXPECT_GE(fused.y_std_m, 0.079);
  EXPECT_GE(fused.yaw_std_rad, 2.0 * vision::kDegToRad - 1e-4);
}

// ============================================================================
// Frame Reuse: Each Camera Frame's Information Is Published Once
// ============================================================================

TEST(FusionEngineUnitTest, StaggeredCamerasPublishEachFramesInformationOnce) {
  const FieldLayout empty_layout;
  constexpr int64_t kStaggerNs = 4LL * vision::kNsPerMs;
  constexpr int kFrames = 20;
  FusedFrameReuseTracker tracker;
  FrameResult a = MakePoseFrameResult(kBaseTimeNs, 3.0, 4.0, 0.0);
  FrameResult b = MakePoseFrameResult(kBaseTimeNs, 3.0, 4.0, 0.0);
  double published_pos_info = 0.0;
  double published_yaw_info = 0.0;
  for (int k = 0; k < kFrames; ++k) {
    const int64_t t = kBaseTimeNs + k * kStaggerNs;
    (k % 2 == 0 ? a : b).capture_time_ns = t;
    const std::vector<PerCameraFusionInput> ins = {
        MakeSimpleCameraInput(0, "cam-a", "a", a),
        MakeSimpleCameraInput(1, "cam-b", "b", b)};
    const auto fused = ComputeMultiCameraFusion(
        ins, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
        vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, t);
    ASSERT_TRUE(fused.valid);
    const auto scales = tracker.StdDevScales(ins, fused);
    ASSERT_TRUE(scales.has_value());
    // Equal-precision cameras: first output is all new, the rest are half new.
    const double expected_scale = (k == 0) ? 1.0 : std::numbers::sqrt2;
    EXPECT_NEAR(scales->position_scale, expected_scale, 1e-9);
    EXPECT_NEAR(scales->yaw_scale, expected_scale, 1e-9);
    published_pos_info += 2.0 / (scales->position_scale * scales->position_scale);
    published_yaw_info += 2.0 / (scales->yaw_scale * scales->yaw_scale);
    tracker.MarkPublished(ins, fused);
    EXPECT_FALSE(tracker.StdDevScales(ins, fused).has_value());
  }
  // 21 distinct frames were seen (two at k = 0, then one per step).
  EXPECT_NEAR(published_pos_info, kFrames + 1.0, 1e-6);
  EXPECT_NEAR(published_yaw_info, kFrames + 1.0, 1e-6);

  tracker.ResetIfClockRewound(kBaseTimeNs - vision::kNsPerS, vision::kNsPerMs);
  EXPECT_EQ(tracker.last_published_timestamp_ns(), 0);
}

TEST(FusionEngineUnitTest,
     ReusedMultiTagYawIsNotDoubleCountedWhenNewSingleTagCameraArrives) {
  const FieldLayout empty_layout;
  FusedFrameReuseTracker tracker;
  const int64_t t0 = kBaseTimeNs;
  const int64_t t1 = kBaseTimeNs + 4LL * vision::kNsPerMs;

  // Multi-tag camera A has tight yaw (0.02 rad); single-tag camera B has very
  // loose visual yaw (10.0 rad) and modest position uncertainty.
  FrameResult a =
      MakePoseFrameResult(t0, 3.0, 4.0, 0.0, 2, 0.04, 0.02, "multi_tag");
  FrameResult b = MakePoseFrameResult(t0, 3.0, 4.0, 0.0, 1, 0.04, 10.0,
                                      "single_tag_low_trust");
  const std::vector<PerCameraFusionInput> ins0 = {
      MakeSimpleCameraInput(0, "cam-a", "a", a),
      MakeSimpleCameraInput(1, "cam-b", "b", b)};
  const auto fused0 = ComputeMultiCameraFusion(
      ins0, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, t0);
  ASSERT_TRUE(fused0.valid);
  tracker.MarkPublished(ins0, fused0);

  // Only single-tag camera B delivers a new frame at t1; multi-tag A is reused.
  b.capture_time_ns = t1;
  const std::vector<PerCameraFusionInput> ins1 = {
      MakeSimpleCameraInput(0, "cam-a", "a", a),
      MakeSimpleCameraInput(1, "cam-b", "b", b)};
  const auto fused1 = ComputeMultiCameraFusion(
      ins1, empty_layout, kTestThresholdM, kTestThresholdDeg, nullptr,
      vision::kStaleFrameThresholdMs, kDefaultMaxSyncSpreadMs, t1);
  ASSERT_TRUE(fused1.valid);

  const auto scales = tracker.StdDevScales(ins1, fused1);
  ASSERT_TRUE(scales.has_value());
  EXPECT_TRUE(std::isfinite(scales->position_scale));
  EXPECT_TRUE(std::isfinite(scales->yaw_scale));
  // Position gets a moderate scale (~2.3x), while yaw is scaled way up so the
  // robot estimator does not double-count camera A's already-published yaw.
  EXPECT_LT(scales->position_scale, 5.0);
  EXPECT_GT(scales->yaw_scale, 100.0);
  EXPECT_GE(fused1.yaw_std_rad * scales->yaw_scale, 10.0);

  // Reset (e.g. on NT4 reconnect) clears history so full precision resumes.
  tracker.Reset();
  const auto after_reset = tracker.StdDevScales(ins1, fused1);
  ASSERT_TRUE(after_reset.has_value());
  EXPECT_NEAR(after_reset->position_scale, 1.0, 1e-9);
  EXPECT_NEAR(after_reset->yaw_scale, 1.0, 1e-9);
}

}  // namespace
}  // namespace vision::server
