// Compile & smoke test for the student example `examples/SwerveVisionSubsystem.hpp`.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "clients/wpilib/tests/wpilib_2027_test_shim.hpp"
#include "clients/wpilib/examples/SwerveVisionSubsystem.hpp"

namespace {

TEST(SwerveVisionSubsystemCompileTest, CompilesAndPublishesTelemetry) {
  wpi::RobotBase::g_is_simulation = true;
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  frc_example::SwerveVisionSubsystem subsystem("0123456789ABCDEF", inst);
  wpi::math::SwerveDrivePoseEstimator<frc_example::kSwerveModuleCount> estimator;

  const int64_t now_us = 10'000'000LL;
  wpi::nt::g_shim_now_ns = now_us * theia::kNsPerUs;
  st->ints["/vision/heartbeat"] = 1;
  st->bools["/vision/healthy"] = true;
  st->strings["/vision/source"] = "live";
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";
  st->bools["/vision/Front_Left/healthy"] = true;
  st->ints["/vision/Front_Left/tag_count"] = 2;
  st->doubles["/vision/Front_Left/fps"] = 60.0;

  theia::VisionObservation obs;
  obs.capture_time_us = now_us - 10'000LL;
  obs.pose_x_m = 3.5;
  obs.pose_y_m = 2.0;
  obs.pose_z_m = 0.05;
  obs.pose_qw = 1.0;
  obs.std_x_m = 0.05;
  obs.std_y_m = 0.05;
  obs.std_yaw_rad = 0.02;
  obs.ambiguity = 0.05;
  obs.tag_count = 2;
  obs.tag_ids[0] = 0;
  obs.tag_ids[1] = 4;
  obs.valid = true;
  obs.source = theia::ObservationSource::kLive;

  std::vector<uint8_t> raw(theia::VisionObservation::kWireBytes, 0);
  wpi::util::Struct<theia::VisionObservation>::Pack(raw, obs);
  st->raw_queues["/vision/fused/observation"].push_back(
      wpi::nt::Timestamped<std::vector<uint8_t>>{now_us * theia::kNsPerUs,
                                                 now_us * theia::kNsPerUs,
                                                 raw});

  EXPECT_EQ(subsystem.Periodic(estimator, wpi::math::Rotation2d{0.1}), 1u);
  EXPECT_TRUE(subsystem.IsVisionHealthy());
  EXPECT_EQ(subsystem.LastRejectionReason(), theia::RejectionReason::kNone);
  EXPECT_TRUE(subsystem.GetSystemStatus().layout_matches_expected);
  EXPECT_TRUE(subsystem.GetFrontLeftStatus().healthy);
  EXPECT_EQ(subsystem.GetFrontLeftStatus().tag_count, 2);
  EXPECT_FALSE(subsystem.GetFrontRightStatus().healthy);
  EXPECT_TRUE(st->bools["/Robot/Vision/healthy"]);
  EXPECT_EQ(st->ints["/Robot/Vision/accepted_count"], 1);
  EXPECT_TRUE(st->published_chassis_velocities.empty());

  // 3-argument Periodic overload publishes robot-relative ChassisVelocities.
  const int64_t next_us = now_us + 20'000LL;
  wpi::nt::g_shim_now_ns = next_us * theia::kNsPerUs;
  st->ints["/vision/heartbeat"] = 2;
  obs.capture_time_us = next_us - 10'000LL;
  wpi::util::Struct<theia::VisionObservation>::Pack(raw, obs);
  st->raw_queues["/vision/fused/observation"].push_back(
      wpi::nt::Timestamped<std::vector<uint8_t>>{next_us * theia::kNsPerUs,
                                                 next_us * theia::kNsPerUs,
                                                 raw});
  EXPECT_EQ(
      subsystem.Periodic(
          estimator, wpi::math::Rotation2d{0.15},
          wpi::math::ChassisVelocities{
              wpi::units::meters_per_second_t{3.0},
              wpi::units::meters_per_second_t{-0.5},
              wpi::units::radians_per_second_t{1.2}}),
      1u);
  ASSERT_EQ(st->published_chassis_velocities.size(), 1u);
  EXPECT_EQ(st->published_chassis_velocities[0].first,
            "/vision/chassis_speeds");
  EXPECT_DOUBLE_EQ(st->published_chassis_velocities[0].second.vx.value(), 3.0);

  subsystem.PublishSimPose(wpi::math::Pose2d{
      wpi::units::meter_t{1.0}, wpi::units::meter_t{2.0},
      wpi::math::Rotation2d{0.0}});
  EXPECT_EQ(st->published_poses3d.size(), 1u);
  wpi::RobotBase::g_is_simulation = false;
}

}  // namespace
