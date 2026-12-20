#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <theia/TheiaCamera.hpp>
#include <theia/TheiaVision.hpp>
#include <wpi/framework/RobotBase.hpp>
#include <wpi/math/estimator/SwerveDrivePoseEstimator.hpp>
#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/math/geometry/Rotation2d.hpp>
#include <wpi/math/kinematics/ChassisVelocities.hpp>
#include <wpi/nt/BooleanTopic.hpp>
#include <wpi/nt/DoubleTopic.hpp>
#include <wpi/nt/IntegerTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StringTopic.hpp>

namespace frc_example {

// Standard four-module FRC swerve drivetrain.
inline constexpr size_t kSwerveModuleCount = 4;

// Default NT4 prefix where Theia publishes vision topics.
inline constexpr std::string_view kDefaultVisionTablePrefix = "/vision";

// Default NT4 prefix where this subsystem publishes pit/dashboard diagnostics.
inline constexpr std::string_view kDefaultTelemetryPrefix = "/Robot/Vision";

// Default camera display names configured in Theia's web UI.
inline constexpr std::string_view kFrontLeftCameraName = "Front Left";
inline constexpr std::string_view kFrontRightCameraName = "Front Right";

// Student example demonstrating WPILib 2027 C++23 integration with TheiaLib.
//
// Drop this class into a Commands v2 (`wpi::cmd::SubsystemBase`), Commands v3,
// or TimedRobot project:
//   1. Construct once during robot startup (passing your expected 16-char field
//      layout hash from Theia's web UI to enforce field-layout parity).
//   2. Call `Periodic(pose_estimator_, gyro_.GetRotation2d())` every 20 ms loop.
//   3. In `SimulationPeriodic()`, call `PublishSimPose(sim_drivetrain_pose)` so
//      Theia renders synthetic AprilTags from your simulated robot pose.
class SwerveVisionSubsystem {
 public:
  explicit SwerveVisionSubsystem(
      std::string expected_layout_hash = {},
      wpi::nt::NetworkTableInstance nt_inst =
          wpi::nt::NetworkTableInstance::GetDefault(),
      std::string_view telemetry_prefix = kDefaultTelemetryPrefix)
      : vision_(nt_inst,
                theia::Config{
                    .table_prefix = std::string{kDefaultVisionTablePrefix},
                    .expected_layout_hash = std::move(expected_layout_hash),
                    .allow_demo_source = wpi::RobotBase::IsSimulation(),
                    .allow_replay_source = false,
                }),
        front_left_cam_(vision_.GetCamera(kFrontLeftCameraName)),
        front_right_cam_(vision_.GetCamera(kFrontRightCameraName)),
        telemetry_prefix_(telemetry_prefix),
        connected_pub_(
            nt_inst.GetBooleanTopic(telemetry_prefix_ + "/connected").Publish()),
        healthy_pub_(
            nt_inst.GetBooleanTopic(telemetry_prefix_ + "/healthy").Publish()),
        disagreement_alert_pub_(
            nt_inst.GetBooleanTopic(telemetry_prefix_ + "/disagreement_alert")
                .Publish()),
        layout_ok_pub_(
            nt_inst.GetBooleanTopic(telemetry_prefix_ + "/layout_ok").Publish()),
        accepted_count_pub_(
            nt_inst.GetIntegerTopic(telemetry_prefix_ + "/accepted_count")
                .Publish()),
        rejected_count_pub_(
            nt_inst.GetIntegerTopic(telemetry_prefix_ + "/rejected_count")
                .Publish()),
        last_applied_pub_(
            nt_inst.GetIntegerTopic(telemetry_prefix_ + "/last_loop_applied")
                .Publish()),
        heartbeat_age_ms_pub_(
            nt_inst.GetIntegerTopic(telemetry_prefix_ + "/heartbeat_age_ms")
                .Publish()),
        last_rejection_pub_(
            nt_inst.GetStringTopic(telemetry_prefix_ + "/last_rejection_reason")
                .Publish()),
        front_left_healthy_pub_(
            nt_inst.GetBooleanTopic(telemetry_prefix_ + "/front_left/healthy")
                .Publish()),
        front_left_tags_pub_(
            nt_inst.GetIntegerTopic(telemetry_prefix_ + "/front_left/tag_count")
                .Publish()),
        front_left_fps_pub_(
            nt_inst.GetDoubleTopic(telemetry_prefix_ + "/front_left/fps")
                .Publish()),
        front_right_healthy_pub_(
            nt_inst.GetBooleanTopic(telemetry_prefix_ + "/front_right/healthy")
                .Publish()),
        front_right_tags_pub_(
            nt_inst
                .GetIntegerTopic(telemetry_prefix_ + "/front_right/tag_count")
                .Publish()),
        front_right_fps_pub_(
            nt_inst.GetDoubleTopic(telemetry_prefix_ + "/front_right/fps")
                .Publish()) {}

  // Sends current gyro heading, drains & safety-gates fused Theia poses,
  // applies accepted measurements to the swerve pose estimator, and updates
  // NT4 diagnostic telemetry. Returns the number of measurements applied.
  size_t Periodic(
      wpi::math::SwerveDrivePoseEstimator<kSwerveModuleCount>& pose_estimator,
      const wpi::math::Rotation2d& field_heading) {
    const size_t applied =
        vision_.UpdatePoseEstimator(pose_estimator, field_heading);
    PublishTelemetry(applied);
    return applied;
  }

  // Sends current gyro heading AND robot-relative chassis velocities (for
  // SE(2) multi-camera shutter-skew compensation on the coprocessor), drains
  // & safety-gates fused Theia poses, applies accepted measurements, and
  // updates NT4 diagnostic telemetry.
  size_t Periodic(
      wpi::math::SwerveDrivePoseEstimator<kSwerveModuleCount>& pose_estimator,
      const wpi::math::Rotation2d& field_heading,
      const theia::ChassisVelocities& robot_relative_velocities) {
    const size_t applied = vision_.UpdatePoseEstimator(
        pose_estimator, field_heading, robot_relative_velocities);
    PublishTelemetry(applied);
    return applied;
  }

  // Publishes ground-truth 2D robot pose to `<prefix>/sim/robot_pose` during
  // desktop simulation so Theia can drive closed-loop synthetic camera feeds.
  void PublishSimPose(const wpi::math::Pose2d& ground_truth_pose) {
    if (wpi::RobotBase::IsSimulation()) {
      vision_.PublishSimRobotPose(ground_truth_pose);
    }
  }

  // Publishes ground-truth 3D robot pose during desktop simulation.
  void PublishSimPose(const wpi::math::Pose3d& ground_truth_pose) {
    if (wpi::RobotBase::IsSimulation()) {
      vision_.PublishSimRobotPose(ground_truth_pose);
    }
  }

  // Exposes full coprocessor and camera status snapshots for pit checks.
  theia::SystemStatus GetSystemStatus() const { return vision_.GetStatus(); }
  theia::CameraStatus GetFrontLeftStatus() const {
    return front_left_cam_.GetStatus();
  }
  theia::CameraStatus GetFrontRightStatus() const {
    return front_right_cam_.GetStatus();
  }

  bool IsVisionHealthy() const { return vision_.IsHealthy(); }
  theia::RejectionReason LastRejectionReason() const noexcept {
    return vision_.LastRejectionReason();
  }

 private:
  void PublishTelemetry(size_t applied_this_loop) {
    const theia::SystemStatus status = vision_.GetStatus();
    connected_pub_.Set(status.connected);
    healthy_pub_.Set(status.healthy);
    disagreement_alert_pub_.Set(status.disagreement_alert);
    layout_ok_pub_.Set(status.layout_matches_expected);
    accepted_count_pub_.Set(static_cast<int64_t>(status.accepted_count));
    rejected_count_pub_.Set(static_cast<int64_t>(status.rejected_count));
    last_applied_pub_.Set(static_cast<int64_t>(applied_this_loop));
    heartbeat_age_ms_pub_.Set(status.heartbeat_age_ms);
    last_rejection_pub_.Set(
        theia::RejectionReasonToString(status.last_rejection_reason));

    const theia::CameraStatus left = front_left_cam_.GetStatus();
    front_left_healthy_pub_.Set(left.healthy);
    front_left_tags_pub_.Set(left.tag_count);
    front_left_fps_pub_.Set(left.fps);

    const theia::CameraStatus right = front_right_cam_.GetStatus();
    front_right_healthy_pub_.Set(right.healthy);
    front_right_tags_pub_.Set(right.tag_count);
    front_right_fps_pub_.Set(right.fps);
  }

  theia::TheiaVision vision_;
  theia::TheiaCamera front_left_cam_;
  theia::TheiaCamera front_right_cam_;

  std::string telemetry_prefix_;
  wpi::nt::BooleanPublisher connected_pub_;
  wpi::nt::BooleanPublisher healthy_pub_;
  wpi::nt::BooleanPublisher disagreement_alert_pub_;
  wpi::nt::BooleanPublisher layout_ok_pub_;
  wpi::nt::IntegerPublisher accepted_count_pub_;
  wpi::nt::IntegerPublisher rejected_count_pub_;
  wpi::nt::IntegerPublisher last_applied_pub_;
  wpi::nt::IntegerPublisher heartbeat_age_ms_pub_;
  wpi::nt::StringPublisher last_rejection_pub_;

  wpi::nt::BooleanPublisher front_left_healthy_pub_;
  wpi::nt::IntegerPublisher front_left_tags_pub_;
  wpi::nt::DoublePublisher front_left_fps_pub_;
  wpi::nt::BooleanPublisher front_right_healthy_pub_;
  wpi::nt::IntegerPublisher front_right_tags_pub_;
  wpi::nt::DoublePublisher front_right_fps_pub_;
};

}  // namespace frc_example
