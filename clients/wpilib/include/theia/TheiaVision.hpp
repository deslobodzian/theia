#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "theia/TheiaCamera.hpp"
#include "theia/Types.hpp"
#include "theia/Version.hpp"
#include "theia/VisionObservation.hpp"
#include "theia/WireCodec.hpp"

#if !defined(THEIA_WPILIB_SHIM)
#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/math/geometry/Rotation2d.hpp>
#if __has_include(<wpi/math/kinematics/ChassisVelocities.hpp>)
#include <wpi/math/kinematics/ChassisVelocities.hpp>
#if __has_include(<wpi/math/kinematics/struct/ChassisVelocitiesStruct.hpp>)
#include <wpi/math/kinematics/struct/ChassisVelocitiesStruct.hpp>
#endif
#define THEIA_HAS_WPI_CHASSIS_VELOCITIES 1
#elif __has_include(<wpi/math/kinematics/ChassisSpeeds.hpp>)
#include <wpi/math/kinematics/ChassisSpeeds.hpp>
#if __has_include(<wpi/math/kinematics/struct/ChassisSpeedsStruct.hpp>)
#include <wpi/math/kinematics/struct/ChassisSpeedsStruct.hpp>
#endif
#define THEIA_HAS_WPI_CHASSIS_SPEEDS 1
#endif
#include <wpi/nt/BooleanTopic.hpp>
#include <wpi/nt/DoubleTopic.hpp>
#include <wpi/nt/IntegerTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StringArrayTopic.hpp>
#include <wpi/nt/StringTopic.hpp>
#include <wpi/nt/StructTopic.hpp>
#include <wpi/nt/ntcore_cpp.hpp>
#include <wpi/units/angular_velocity.hpp>
#include <wpi/units/time.hpp>
#include <wpi/units/velocity.hpp>
#include <wpi/util/array.hpp>
#endif

namespace theia {

#if defined(THEIA_WPILIB_SHIM) || defined(THEIA_HAS_WPI_CHASSIS_VELOCITIES)
// WPILib 2027 robot-relative chassis velocity struct (vx, vy, omega).
using ChassisVelocities = wpi::math::ChassisVelocities;
#define THEIA_HAS_CHASSIS_VELOCITIES_API 1
#elif defined(THEIA_HAS_WPI_CHASSIS_SPEEDS)
// Fallback for pre-rename WPILib 2027 alpha toolchains.
using ChassisVelocities = wpi::math::ChassisSpeeds;
#define THEIA_HAS_CHASSIS_VELOCITIES_API 1
#endif

namespace detail {

inline bool IsFinitePose3d(const wpi::math::Pose3d& pose) noexcept {
  const auto& q = pose.Rotation().GetQuaternion();
  if (!std::isfinite(pose.X().value()) || !std::isfinite(pose.Y().value()) ||
      !std::isfinite(pose.Z().value()) || !std::isfinite(q.W()) ||
      !std::isfinite(q.X()) || !std::isfinite(q.Y()) || !std::isfinite(q.Z())) {
    return false;
  }
  const double qnorm_sq =
      q.W() * q.W() + q.X() * q.X() + q.Y() * q.Y() + q.Z() * q.Z();
  return std::isfinite(qnorm_sq) && qnorm_sq >= kMinQuaternionNormSq;
}

#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
inline bool IsFiniteChassisVelocities(const ChassisVelocities& v) noexcept {
  return std::isfinite(v.vx.value()) && std::isfinite(v.vy.value()) &&
         std::isfinite(v.omega.value());
}
#endif

}  // namespace detail

// Primary WPILib 2027 C++23 client for the Theia vision coprocessor.
//
// Typical usage inside a drivetrain or vision subsystem:
//   theia::TheiaVision vision_{theia::Config{
//       .expected_layout_hash = "0123456789abcdef",
//   }};
//   // In Periodic():
//   vision_.UpdatePoseEstimator(pose_estimator_, gyro_.GetRotation2d());
class TheiaVision {
 public:
  explicit TheiaVision(Config config = {})
      : TheiaVision(wpi::nt::NetworkTableInstance::GetDefault(),
                    std::move(config)) {}

  explicit TheiaVision(wpi::nt::NetworkTableInstance inst, Config config = {})
      : inst_(std::move(inst)),
        config_(std::move(config)),
        table_prefix_(NormalizeTablePrefix(config_.table_prefix)),
        effective_poll_storage_(config_.poll_storage > 0u
                                    ? config_.poll_storage
                                    : kDefaultPollStorage) {
    config_.table_prefix = table_prefix_;
    config_.expected_layout_hash = ToLowerAscii(config_.expected_layout_hash);
    wpi::nt::PubSubOptions obs_opts;
    obs_opts.pollStorage = effective_poll_storage_;
    fused_obs_sub_ =
        inst_
            .GetStructTopic<VisionObservation>(table_prefix_ +
                                               "/fused/observation")
            .Subscribe(VisionObservation{}, obs_opts);

    heartbeat_sub_ =
        inst_.GetIntegerTopic(table_prefix_ + "/heartbeat").Subscribe(0);
    healthy_sub_ =
        inst_.GetBooleanTopic(table_prefix_ + "/healthy").Subscribe(false);
    demo_sub_ = inst_.GetBooleanTopic(table_prefix_ + "/demo").Subscribe(false);
    replay_sub_ =
        inst_.GetBooleanTopic(table_prefix_ + "/replay").Subscribe(false);
    source_sub_ =
        inst_.GetStringTopic(table_prefix_ + "/source").Subscribe("");
    disagreement_alert_sub_ =
        inst_.GetBooleanTopic(table_prefix_ + "/fused/disagreement_alert")
            .Subscribe(false);
    disagreement_m_sub_ =
        inst_.GetDoubleTopic(table_prefix_ + "/fused/disagreement_m")
            .Subscribe(0.0);
    disagreement_deg_sub_ =
        inst_.GetDoubleTopic(table_prefix_ + "/fused/disagreement_deg")
            .Subscribe(0.0);
    contributing_cameras_sub_ =
        inst_.GetStringArrayTopic(table_prefix_ + "/fused/contributing_cameras")
            .Subscribe({});
    layout_name_sub_ =
        inst_.GetStringTopic(table_prefix_ + "/field_layout_name")
            .Subscribe("");
    layout_version_sub_ =
        inst_.GetStringTopic(table_prefix_ + "/field_layout_version")
            .Subscribe("");
    layout_hash_sub_ =
        inst_.GetStringTopic(table_prefix_ + "/field_layout_hash")
            .Subscribe("");
    layout_error_sub_ =
        inst_.GetStringTopic(table_prefix_ + "/layout_error").Subscribe("");

    // keepDuplicates = true refreshes Theia's GyroHistoryBuffer timestamps
    // even while the robot is stationary.
    wpi::nt::PubSubOptions gyro_opts;
    gyro_opts.keepDuplicates = true;
    gyro_pub_ =
        inst_
            .GetStructTopic<wpi::math::Rotation2d>(table_prefix_ +
                                                   "/gyro_rotation2d")
            .Publish(gyro_opts);
  }

  TheiaVision(const TheiaVision&) = delete;
  TheiaVision& operator=(const TheiaVision&) = delete;
  TheiaVision(TheiaVision&&) = default;
  TheiaVision& operator=(TheiaVision&&) = default;

  // Publishes field-relative robot heading on `<prefix>/gyro_rotation2d` with
  // keepDuplicates = true and flushes immediately. Ignores non-finite angles.
  void SendGyroHeading(const wpi::math::Rotation2d& field_heading) {
    if (SetGyroHeadingNoFlush(field_heading)) {
      inst_.Flush();
    }
  }

#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
  // Publishes robot-relative chassis velocities (`+X` forward m/s, `+Y` left
  // m/s, `+omega` CCW rad/s) on `<prefix>/chassis_speeds` with
  // keepDuplicates = true and flushes immediately. Enables SE(2) multi-camera
  // shutter-skew compensation and motion-safe quarantine on the coprocessor.
  // Lazily creates the publisher on first valid call; ignores non-finite inputs.
  void SendChassisVelocities(
      const ChassisVelocities& robot_relative_velocities) {
    if (SetChassisVelocitiesNoFlush(robot_relative_velocities)) {
      inst_.Flush();
    }
  }

  // Strongly-typed WPILib units convenience overload of SendChassisVelocities.
  void SendChassisVelocities(wpi::units::meters_per_second_t vx,
                             wpi::units::meters_per_second_t vy,
                             wpi::units::radians_per_second_t omega) {
    SendChassisVelocities(ChassisVelocities{vx, vy, omega});
  }

  // Plain SI scalar convenience overload (m/s, m/s, rad/s) of
  // SendChassisVelocities.
  void SendChassisVelocities(double vx_mps, double vy_mps, double omega_rad_s) {
    SendChassisVelocities(
        ChassisVelocities{wpi::units::meters_per_second_t{vx_mps},
                          wpi::units::meters_per_second_t{vy_mps},
                          wpi::units::radians_per_second_t{omega_rad_s}});
  }

  // Forwarding aliases using legacy WPILib `ChassisSpeeds` naming.
  void SendChassisSpeeds(const ChassisVelocities& robot_relative_velocities) {
    SendChassisVelocities(robot_relative_velocities);
  }
  void SendChassisSpeeds(wpi::units::meters_per_second_t vx,
                         wpi::units::meters_per_second_t vy,
                         wpi::units::radians_per_second_t omega) {
    SendChassisVelocities(vx, vy, omega);
  }
  void SendChassisSpeeds(double vx_mps, double vy_mps, double omega_rad_s) {
    SendChassisVelocities(vx_mps, vy_mps, omega_rad_s);
  }
#endif

  // Publishes a 3D ground-truth robot pose on `<prefix>/sim/robot_pose`
  // (`struct:Pose3d`) for closed-loop simulation. Ignores non-finite poses.
  void PublishSimRobotPose(const wpi::math::Pose3d& pose) {
    if (!detail::IsFinitePose3d(pose)) {
      return;
    }
    EnsureSimPosePublisher();
    sim_pose_pub_.Set(pose);
    inst_.Flush();
  }

  // Publishes a 2D ground-truth robot pose promoted to Z = 0 on
  // `<prefix>/sim/robot_pose` (`struct:Pose3d`) for closed-loop simulation.
  void PublishSimRobotPose(const wpi::math::Pose2d& pose) {
    if (!std::isfinite(pose.X().value()) || !std::isfinite(pose.Y().value()) ||
        !std::isfinite(pose.Rotation().Radians().value())) {
      return;
    }
    PublishSimRobotPose(wpi::math::Pose3d{pose});
  }

  // Sends robot heading, checks heartbeat & health gates, drains the fused
  // observation queue, validates every observation fail-closed, and returns
  // accepted PoseEstimates using the local WPILib 2027 NT4 clock (nanoseconds).
  std::vector<PoseEstimate> PollEstimates(
      const wpi::math::Rotation2d& field_heading) {
    return PollEstimatesImpl(field_heading, wpi::nt::Now());
  }

  // Deterministic injectable-clock overload for unit tests and replay harnesses.
  std::vector<PoseEstimate> PollEstimates(
      const wpi::math::Rotation2d& field_heading,
      wpi::units::nanosecond_t now_ns) {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      SendGyroHeading(field_heading);
      const auto dropped = fused_obs_sub_.ReadQueue();
      rejected_count_ += dropped.size();
      last_rejection_reason_ = RejectionReason::kNotConnected;
      return {};
    }
    return PollEstimatesImpl(field_heading, now_ns_i64);
  }

#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
  // Sends both field-relative gyro heading and robot-relative chassis
  // velocities (single NT4 flush) for full SE(2) multi-camera shutter-skew
  // compensation, then polls and validates fused vision PoseEstimates.
  std::vector<PoseEstimate> PollEstimates(
      const wpi::math::Rotation2d& field_heading,
      const ChassisVelocities& robot_relative_velocities) {
    return PollEstimatesWithVelocitiesImpl(
        field_heading, robot_relative_velocities, wpi::nt::Now());
  }

  // Deterministic injectable-clock overload of PollEstimates with chassis
  // velocities.
  std::vector<PoseEstimate> PollEstimates(
      const wpi::math::Rotation2d& field_heading,
      const ChassisVelocities& robot_relative_velocities,
      wpi::units::nanosecond_t now_ns) {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      SendHeadingAndVelocities(field_heading, robot_relative_velocities);
      const auto dropped = fused_obs_sub_.ReadQueue();
      rejected_count_ += dropped.size();
      last_rejection_reason_ = RejectionReason::kNotConnected;
      return {};
    }
    return PollEstimatesWithVelocitiesImpl(
        field_heading, robot_relative_velocities, now_ns_i64);
  }
#endif

  // Polls validated vision estimates and feeds them into any WPILib 2027 2D/3D
  // or custom pose estimator exposing AddVisionMeasurement(...).
  // Returns the number of accepted vision measurements applied.
  //
  // NOTE: Feed EITHER TheiaVision::UpdatePoseEstimator() (fused multi-camera)
  // OR per-camera TheiaCamera::UpdatePoseEstimator() into a pose estimator —
  // never both, to avoid double-counting vision measurements.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator,
                             const wpi::math::Rotation2d& field_heading) {
    return detail::ApplyEstimatesToEstimator(estimator,
                                             PollEstimates(field_heading));
  }

  // Injectable-clock overload of UpdatePoseEstimator for deterministic tests.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator,
                             const wpi::math::Rotation2d& field_heading,
                             wpi::units::nanosecond_t now_ns) {
    return detail::ApplyEstimatesToEstimator(
        estimator, PollEstimates(field_heading, now_ns));
  }

#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
  // Sends field heading and robot-relative chassis velocities (single NT4
  // flush), then feeds all accepted fused estimates into `estimator`.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(
      Estimator& estimator, const wpi::math::Rotation2d& field_heading,
      const ChassisVelocities& robot_relative_velocities) {
    return detail::ApplyEstimatesToEstimator(
        estimator, PollEstimates(field_heading, robot_relative_velocities));
  }

  // Injectable-clock overload of UpdatePoseEstimator with chassis velocities.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator,
                             const wpi::math::Rotation2d& field_heading,
                             const ChassisVelocities& robot_relative_velocities,
                             wpi::units::nanosecond_t now_ns) {
    return detail::ApplyEstimatesToEstimator(
        estimator,
        PollEstimates(field_heading, robot_relative_velocities, now_ns));
  }
#endif

  // Samples `<prefix>/heartbeat` and updates the liveness watchdog without
  // publishing gyro headings or draining vision observations. Call in
  // DisabledPeriodic() / pit checks so GetStatus() and IsConnected() report
  // live coprocessor connectivity even when UpdatePoseEstimator() is not run.
  void RefreshHeartbeat() { UpdateHeartbeatImpl(wpi::nt::Now()); }

  // Deterministic injectable-clock overload of RefreshHeartbeat().
  void RefreshHeartbeat(wpi::units::nanosecond_t now_ns) {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return;
    }
    UpdateHeartbeatImpl(now_ns_i64);
  }

  // Creates a per-camera reader handle for `<prefix>/<sanitized_camera_name>`,
  // inheriting this client's Config safety gates. Store the returned
  // TheiaCamera as a member rather than recreating per loop.
  TheiaCamera GetCamera(std::string_view camera_name) const {
    return TheiaCamera{inst_, camera_name, config_};
  }

  // Heartbeat liveness checks (true iff Theia's heartbeat advanced within
  // config.heartbeat_timeout_ms).
  bool IsHeartbeatAlive(wpi::units::nanosecond_t now_ns) const noexcept {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return false;
    }
    return IsHeartbeatAliveImpl(now_ns_i64);
  }

  bool IsConnected(wpi::units::nanosecond_t now_ns) const noexcept {
    return IsHeartbeatAlive(now_ns);
  }

  bool IsConnected() const noexcept {
    return IsHeartbeatAliveImpl(wpi::nt::Now());
  }

  // Raw retained `<prefix>/healthy` topic from the Theia coprocessor.
  bool IsServerHealthy() const { return healthy_sub_.Get(); }

  // Fail-closed overall health: requires both a live heartbeat and healthy
  // coprocessor state so a retained `healthy=true` never masks a crash.
  bool IsHealthy(wpi::units::nanosecond_t now_ns) const {
    return IsConnected(now_ns) && IsServerHealthy();
  }

  bool IsHealthy() const {
    return IsHeartbeatAliveImpl(wpi::nt::Now()) && IsServerHealthy();
  }

  bool HasDisagreementAlert() const { return disagreement_alert_sub_.Get(); }

  bool LayoutMatchesExpected() const {
    return config_.expected_layout_hash.empty() ||
           ToLowerAscii(layout_hash_sub_.Get()) == config_.expected_layout_hash;
  }

  RejectionReason LastRejectionReason() const noexcept {
    return last_rejection_reason_;
  }

  SystemStatus GetStatus(wpi::units::nanosecond_t now_ns) const {
    int64_t now_ns_i64 = 0;
    const bool valid_time = detail::TryNanosecondsToInt64(now_ns, &now_ns_i64);
    return BuildStatus(valid_time, now_ns_i64);
  }

  SystemStatus GetStatus() const {
    return BuildStatus(/*valid_time=*/true, wpi::nt::Now());
  }

  const Config& GetConfig() const noexcept { return config_; }
  const std::string& TablePrefix() const noexcept { return table_prefix_; }
  uint64_t AcceptedCount() const noexcept { return accepted_count_; }
  uint64_t RejectedCount() const noexcept { return rejected_count_; }
  int64_t LatestHeartbeat() const noexcept { return last_heartbeat_value_; }

  // Clears diagnostic counters and last rejection reason without disturbing
  // heartbeat or duplicate-timestamp safety watermarks.
  void ResetDiagnostics() noexcept {
    accepted_count_ = 0;
    rejected_count_ = 0;
    last_rejection_reason_ = RejectionReason::kNone;
  }

 private:
  bool SetGyroHeadingNoFlush(const wpi::math::Rotation2d& field_heading) {
    if (!std::isfinite(field_heading.Radians().value())) {
      return false;
    }
    gyro_pub_.Set(field_heading);
    return true;
  }

#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
  void EnsureChassisVelocitiesPublisher() {
    if (!chassis_vel_pub_initialized_) {
      // keepDuplicates = true refreshes Theia's ChassisVelocityHistoryBuffer
      // timestamps even while cruising at constant velocity or stationary.
      wpi::nt::PubSubOptions vel_opts;
      vel_opts.keepDuplicates = true;
      chassis_vel_pub_ =
          inst_
              .GetStructTopic<ChassisVelocities>(table_prefix_ +
                                                 "/chassis_speeds")
              .Publish(vel_opts);
      chassis_vel_pub_initialized_ = true;
    }
  }

  bool SetChassisVelocitiesNoFlush(
      const ChassisVelocities& robot_relative_velocities) {
    if (!detail::IsFiniteChassisVelocities(robot_relative_velocities)) {
      return false;
    }
    EnsureChassisVelocitiesPublisher();
    chassis_vel_pub_.Set(robot_relative_velocities);
    return true;
  }

  void SendHeadingAndVelocities(
      const wpi::math::Rotation2d& field_heading,
      const ChassisVelocities& robot_relative_velocities) {
    const bool sent_gyro = SetGyroHeadingNoFlush(field_heading);
    const bool sent_vel =
        SetChassisVelocitiesNoFlush(robot_relative_velocities);
    if (sent_gyro || sent_vel) {
      inst_.Flush();
    }
  }
#endif

  void EnsureSimPosePublisher() {
    if (!sim_pose_pub_initialized_) {
      wpi::nt::PubSubOptions sim_opts;
      sim_opts.keepDuplicates = true;
      sim_pose_pub_ =
          inst_
              .GetStructTopic<wpi::math::Pose3d>(table_prefix_ +
                                                 "/sim/robot_pose")
              .Publish(sim_opts);
      sim_pose_pub_initialized_ = true;
    }
  }

  bool IsHeartbeatAliveImpl(int64_t now_ns) const noexcept {
    return detail::IsHeartbeatAlive(now_ns, config_.heartbeat_timeout_ms,
                                    last_heartbeat_value_,
                                    last_heartbeat_advance_ns_);
  }

  int64_t HeartbeatAgeMsImpl(int64_t now_ns) const noexcept {
    return detail::HeartbeatAgeMs(now_ns, last_heartbeat_value_,
                                  last_heartbeat_advance_ns_);
  }

  void UpdateHeartbeatImpl(int64_t now_ns) {
    const int64_t hb = heartbeat_sub_.Get();
    if (hb > 0 && hb != last_heartbeat_value_) {
      if (hb < last_heartbeat_value_) {
        // Mid-match vision server restart (monotonic counter reset to 1):
        // clear duplicate-timestamp watermark so fresh post-restart frames are
        // accepted immediately (still bounded by age/skew checks below).
        last_capture_time_us_ = 0;
      }
      last_heartbeat_value_ = hb;
      last_heartbeat_advance_ns_ = now_ns;
    }
  }

  bool IsTopicSourceAllowed() const {
    return detail::IsTopicSourceAllowed(demo_sub_.Get(), replay_sub_.Get(),
                                        source_sub_.Get(), config_);
  }

  std::vector<PoseEstimate> PollEstimatesImpl(
      const wpi::math::Rotation2d& field_heading, int64_t now_ns) {
    SendGyroHeading(field_heading);
    return DrainAndValidateFusedQueue(now_ns);
  }

#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
  std::vector<PoseEstimate> PollEstimatesWithVelocitiesImpl(
      const wpi::math::Rotation2d& field_heading,
      const ChassisVelocities& robot_relative_velocities, int64_t now_ns) {
    SendHeadingAndVelocities(field_heading, robot_relative_velocities);
    return DrainAndValidateFusedQueue(now_ns);
  }
#endif

  std::vector<PoseEstimate> DrainAndValidateFusedQueue(int64_t now_ns) {
    // Always drain the NT4 queue so stale poses never linger across gate flips.
    const auto samples = fused_obs_sub_.ReadQueue();

    UpdateHeartbeatImpl(now_ns);

    RejectionReason system_gate = RejectionReason::kNone;
    if (!IsHeartbeatAliveImpl(now_ns)) {
      system_gate = RejectionReason::kNotConnected;
    } else if (!IsServerHealthy()) {
      system_gate = RejectionReason::kUnhealthy;
    } else if (!IsTopicSourceAllowed()) {
      system_gate = RejectionReason::kDisallowedSource;
    } else if (HasDisagreementAlert()) {
      system_gate = RejectionReason::kDisagreementAlert;
    } else if (!LayoutMatchesExpected()) {
      system_gate = RejectionReason::kLayoutHashMismatch;
    }

    if (system_gate != RejectionReason::kNone) {
      last_rejection_reason_ = system_gate;
      rejected_count_ += samples.size();
      return {};
    }

    const int64_t now_us = now_ns / kNsPerUs;
    std::vector<PoseEstimate> accepted;
    accepted.reserve(samples.size());

    for (const auto& sample : samples) {
      const VisionObservation& obs = sample.value;
      wpi::util::array<double, kPose2dStdDevCount> eff_std_devs{0.0, 0.0, 0.0};
      const RejectionReason reason = detail::ValidateObservation(
          obs, config_, /*check_time=*/true, now_us, /*check_monotonic=*/true,
          last_capture_time_us_, &eff_std_devs);
      if (reason != RejectionReason::kNone) {
        ++rejected_count_;
        last_rejection_reason_ = reason;
        continue;
      }

      last_capture_time_us_ = obs.capture_time_us;
      ++accepted_count_;
      accepted.push_back(detail::BuildPoseEstimate(obs, config_, eff_std_devs));
    }

    return accepted;
  }

  SystemStatus BuildStatus(bool valid_time, int64_t now_ns) const {
    SystemStatus status;
    status.connected = valid_time && IsHeartbeatAliveImpl(now_ns);
    status.server_healthy = IsServerHealthy();
    status.healthy = status.connected && status.server_healthy;
    status.disagreement_alert = HasDisagreementAlert();
    status.disagreement_m = disagreement_m_sub_.Get();
    status.disagreement_deg = disagreement_deg_sub_.Get();
    status.demo_mode = demo_sub_.Get();
    status.replay_mode = replay_sub_.Get();
    status.source = source_sub_.Get();
    status.source_allowed = IsTopicSourceAllowed();
    status.field_layout_name = layout_name_sub_.Get();
    status.field_layout_version = layout_version_sub_.Get();
    status.field_layout_hash = layout_hash_sub_.Get();
    status.layout_error = layout_error_sub_.Get();
    status.layout_matches_expected =
        config_.expected_layout_hash.empty() ||
        ToLowerAscii(status.field_layout_hash) == config_.expected_layout_hash;
    status.contributing_cameras = contributing_cameras_sub_.Get();
    status.latest_heartbeat = last_heartbeat_value_;
    status.heartbeat_age_ms =
        valid_time ? HeartbeatAgeMsImpl(now_ns) : int64_t{-1};
    status.accepted_count = accepted_count_;
    status.rejected_count = rejected_count_;
    status.last_rejection_reason = last_rejection_reason_;
    return status;
  }

  wpi::nt::NetworkTableInstance inst_;
  Config config_;
  std::string table_prefix_;
  unsigned int effective_poll_storage_{kDefaultPollStorage};

  wpi::nt::StructSubscriber<VisionObservation> fused_obs_sub_;
  wpi::nt::IntegerSubscriber heartbeat_sub_;
  wpi::nt::BooleanSubscriber healthy_sub_;
  wpi::nt::BooleanSubscriber demo_sub_;
  wpi::nt::BooleanSubscriber replay_sub_;
  wpi::nt::StringSubscriber source_sub_;
  wpi::nt::BooleanSubscriber disagreement_alert_sub_;
  wpi::nt::DoubleSubscriber disagreement_m_sub_;
  wpi::nt::DoubleSubscriber disagreement_deg_sub_;
  wpi::nt::StringArraySubscriber contributing_cameras_sub_;
  wpi::nt::StringSubscriber layout_name_sub_;
  wpi::nt::StringSubscriber layout_version_sub_;
  wpi::nt::StringSubscriber layout_hash_sub_;
  wpi::nt::StringSubscriber layout_error_sub_;

  wpi::nt::StructPublisher<wpi::math::Rotation2d> gyro_pub_;
#if defined(THEIA_HAS_CHASSIS_VELOCITIES_API)
  wpi::nt::StructPublisher<ChassisVelocities> chassis_vel_pub_;
  bool chassis_vel_pub_initialized_{false};
#endif
  wpi::nt::StructPublisher<wpi::math::Pose3d> sim_pose_pub_;
  bool sim_pose_pub_initialized_{false};

  int64_t last_heartbeat_value_{0};
  int64_t last_heartbeat_advance_ns_{-1};
  int64_t last_capture_time_us_{0};
  uint64_t accepted_count_{0};
  uint64_t rejected_count_{0};
  RejectionReason last_rejection_reason_{RejectionReason::kNone};
};

}  // namespace theia
