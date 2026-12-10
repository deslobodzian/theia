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
#include <wpi/nt/BooleanTopic.hpp>
#include <wpi/nt/DoubleTopic.hpp>
#include <wpi/nt/IntegerTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StringArrayTopic.hpp>
#include <wpi/nt/StringTopic.hpp>
#include <wpi/nt/StructTopic.hpp>
#include <wpi/nt/ntcore_cpp.hpp>
#include <wpi/units/time.hpp>
#include <wpi/util/array.hpp>
#endif

namespace theia {

namespace detail {

// Concepts matching WPILib 2027 2D/3D pose estimators (SwerveDrivePoseEstimator,
// SwerveDrivePoseEstimator3d, DifferentialDrivePoseEstimator,
// MecanumDrivePoseEstimator) and custom estimators exposing AddVisionMeasurement.
template <typename Estimator>
concept AcceptsPose2dWithStdDevs = requires(
    Estimator& est, const wpi::math::Pose2d& pose,
    wpi::units::second_t timestamp,
    const wpi::util::array<double, kPose2dStdDevCount>& std_devs) {
  est.AddVisionMeasurement(pose, timestamp, std_devs);
};

template <typename Estimator>
concept AcceptsPose3dWithStdDevs = requires(
    Estimator& est, const wpi::math::Pose3d& pose,
    wpi::units::second_t timestamp,
    const wpi::util::array<double, kPose3dStdDevCount>& std_devs) {
  est.AddVisionMeasurement(pose, timestamp, std_devs);
};

template <typename Estimator>
concept AcceptsPose2d = requires(Estimator& est, const wpi::math::Pose2d& pose,
                                 wpi::units::second_t timestamp) {
  est.AddVisionMeasurement(pose, timestamp);
};

template <typename Estimator>
concept AcceptsPose3d = requires(Estimator& est, const wpi::math::Pose3d& pose,
                                 wpi::units::second_t timestamp) {
  est.AddVisionMeasurement(pose, timestamp);
};

template <typename Estimator>
concept VisionPoseEstimator =
    AcceptsPose2dWithStdDevs<Estimator> || AcceptsPose3dWithStdDevs<Estimator> ||
    AcceptsPose2d<Estimator> || AcceptsPose3d<Estimator>;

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

// Safely converts a double-valued nanosecond_t to int64_t without UB on
// non-finite or out-of-range values.
inline bool TryNanosecondsToInt64(wpi::units::nanosecond_t t,
                                  int64_t* out_ns) noexcept {
  const double raw = t.value();
  // 2^63 is exactly representable in IEEE-754 double; strictly less than 2^63
  // and >= -2^63 ensures exact conversion to int64_t without UB.
  constexpr double kMinI64AsDouble = -9223372036854775808.0;
  constexpr double kMaxI64ExclusiveAsDouble = 9223372036854775808.0;
  if (!std::isfinite(raw) || raw < kMinI64AsDouble ||
      raw >= kMaxI64ExclusiveAsDouble) {
    return false;
  }
  *out_ns = static_cast<int64_t>(raw);
  return true;
}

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
    if (!std::isfinite(field_heading.Radians().value())) {
      return;
    }
    gyro_pub_.Set(field_heading);
    inst_.Flush();
  }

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

  // Polls validated vision estimates and feeds them into any WPILib 2027 2D/3D
  // or custom pose estimator exposing AddVisionMeasurement(...).
  // Returns the number of accepted vision measurements applied.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator,
                             const wpi::math::Rotation2d& field_heading) {
    return ApplyEstimatesToEstimator(estimator, PollEstimates(field_heading));
  }

  // Injectable-clock overload of UpdatePoseEstimator for deterministic tests.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator,
                             const wpi::math::Rotation2d& field_heading,
                             wpi::units::nanosecond_t now_ns) {
    return ApplyEstimatesToEstimator(estimator,
                                     PollEstimates(field_heading, now_ns));
  }

  // Creates a per-camera reader handle for `<prefix>/<sanitized_camera_name>`.
  // Store the returned TheiaCamera as a member rather than recreating per loop.
  TheiaCamera GetCamera(std::string_view camera_name) const {
    return TheiaCamera{inst_, camera_name, table_prefix_,
                       effective_poll_storage_};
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
           layout_hash_sub_.Get() == config_.expected_layout_hash;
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
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  static size_t ApplyEstimatesToEstimator(
      Estimator& estimator, const std::vector<PoseEstimate>& estimates) {
    for (const auto& est : estimates) {
      if constexpr (detail::AcceptsPose2dWithStdDevs<Estimator>) {
        estimator.AddVisionMeasurement(est.pose2d, est.timestamp_sec,
                                       est.std_devs);
      } else if constexpr (detail::AcceptsPose3dWithStdDevs<Estimator>) {
        estimator.AddVisionMeasurement(est.pose3d, est.timestamp_sec,
                                       est.StdDevs3d());
      } else if constexpr (detail::AcceptsPose2d<Estimator>) {
        estimator.AddVisionMeasurement(est.pose2d, est.timestamp_sec);
      } else {
        estimator.AddVisionMeasurement(est.pose3d, est.timestamp_sec);
      }
    }
    return estimates.size();
  }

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
    if (config_.heartbeat_timeout_ms <= 0 || last_heartbeat_value_ <= 0 ||
        last_heartbeat_advance_ns_ < 0 || now_ns < last_heartbeat_advance_ns_) {
      return false;
    }
    const int64_t elapsed_ns = now_ns - last_heartbeat_advance_ns_;
    return elapsed_ns <= detail::SaturatingMsToNs(config_.heartbeat_timeout_ms);
  }

  int64_t HeartbeatAgeMsImpl(int64_t now_ns) const noexcept {
    if (last_heartbeat_value_ <= 0 || last_heartbeat_advance_ns_ < 0 ||
        now_ns < last_heartbeat_advance_ns_) {
      return -1;
    }
    return (now_ns - last_heartbeat_advance_ns_) / kNsPerMs;
  }

  bool IsObservationSourceAllowed(ObservationSource source) const noexcept {
    switch (source) {
      case ObservationSource::kLive:
        return true;
      case ObservationSource::kDemo:
        return config_.allow_demo_source;
      case ObservationSource::kReplay:
        return config_.allow_replay_source;
      default:
        return false;
    }
  }

  bool IsTopicSourceAllowed() const {
    if (demo_sub_.Get() && !config_.allow_demo_source) {
      return false;
    }
    if (replay_sub_.Get() && !config_.allow_replay_source) {
      return false;
    }
    const std::string src = source_sub_.Get();
    if (src.empty() || src == "live") {
      return true;
    }
    if (src == "demo") {
      return config_.allow_demo_source;
    }
    if (src == "replay") {
      return config_.allow_replay_source;
    }
    return false;
  }

  RejectionReason ValidateObservation(
      const VisionObservation& obs, int64_t now_us,
      wpi::util::array<double, kPose2dStdDevCount>* out_std_devs)
      const noexcept {
    if (!obs.valid || obs.capture_time_us <= 0 || obs.tag_count <= 0) {
      return RejectionReason::kInvalidObservation;
    }
    if (!IsObservationSourceAllowed(obs.source)) {
      return RejectionReason::kDisallowedSource;
    }
    if (obs.capture_time_us <= last_capture_time_us_) {
      return RejectionReason::kDuplicateTimestamp;
    }

    if (config_.max_observation_age_ms < 0) {
      return RejectionReason::kStaleTimestamp;
    }
    if (config_.max_future_skew_ms < 0) {
      return RejectionReason::kFutureTimestamp;
    }
    const int64_t max_age_us =
        detail::SaturatingMsToUs(config_.max_observation_age_ms);
    const int64_t max_future_us =
        detail::SaturatingMsToUs(config_.max_future_skew_ms);
    // Overflow-safe comparisons: now_us - obs.capture_time_us > max_age_us
    // and obs.capture_time_us - now_us > max_future_us.
    if (now_us > obs.capture_time_us &&
        (now_us - obs.capture_time_us) > max_age_us) {
      return RejectionReason::kStaleTimestamp;
    }
    if (obs.capture_time_us > now_us &&
        (obs.capture_time_us - now_us) > max_future_us) {
      return RejectionReason::kFutureTimestamp;
    }

    if (!std::isfinite(obs.pose_x_m) || !std::isfinite(obs.pose_y_m) ||
        !std::isfinite(obs.pose_z_m) || !std::isfinite(obs.pose_qw) ||
        !std::isfinite(obs.pose_qx) || !std::isfinite(obs.pose_qy) ||
        !std::isfinite(obs.pose_qz) || !std::isfinite(obs.std_x_m) ||
        !std::isfinite(obs.std_y_m) || !std::isfinite(obs.std_yaw_rad) ||
        !std::isfinite(obs.ambiguity)) {
      return RejectionReason::kNonFiniteValues;
    }

    const double qnorm_sq =
        obs.pose_qw * obs.pose_qw + obs.pose_qx * obs.pose_qx +
        obs.pose_qy * obs.pose_qy + obs.pose_qz * obs.pose_qz;
    if (!std::isfinite(qnorm_sq) || qnorm_sq < kMinQuaternionNormSq) {
      return RejectionReason::kInvalidQuaternion;
    }

    if (!std::isfinite(config_.max_pose_z_m) ||
        (config_.max_pose_z_m > 0.0 &&
         std::abs(obs.pose_z_m) > config_.max_pose_z_m)) {
      return RejectionReason::kPoseOutOfZBounds;
    }

    if (!std::isfinite(config_.max_single_tag_ambiguity) ||
        config_.max_single_tag_ambiguity < 0.0 || obs.ambiguity < 0.0 ||
        (obs.tag_count == 1 &&
         !(obs.ambiguity <= config_.max_single_tag_ambiguity))) {
      return RejectionReason::kHighAmbiguity;
    }

    if (!std::isfinite(config_.min_xy_std_m) ||
        !std::isfinite(config_.min_yaw_std_rad) ||
        config_.min_xy_std_m <= 0.0 || config_.min_yaw_std_rad <= 0.0 ||
        obs.std_x_m <= 0.0 || obs.std_y_m <= 0.0 || obs.std_yaw_rad <= 0.0) {
      return RejectionReason::kInvalidStdDevs;
    }

    double eff_std_x = obs.std_x_m;
    double eff_std_y = obs.std_y_m;
    double eff_std_yaw = obs.std_yaw_rad;
    if (config_.clamp_std_devs) {
      eff_std_x = std::max(eff_std_x, config_.min_xy_std_m);
      eff_std_y = std::max(eff_std_y, config_.min_xy_std_m);
      eff_std_yaw = std::max(eff_std_yaw, config_.min_yaw_std_rad);
    } else if (!(eff_std_x >= config_.min_xy_std_m) ||
               !(eff_std_y >= config_.min_xy_std_m) ||
               !(eff_std_yaw >= config_.min_yaw_std_rad)) {
      return RejectionReason::kStdDevBelowFloor;
    }

    *out_std_devs = wpi::util::array<double, kPose2dStdDevCount>{
        eff_std_x, eff_std_y, eff_std_yaw};
    return RejectionReason::kNone;
  }

  std::vector<PoseEstimate> PollEstimatesImpl(
      const wpi::math::Rotation2d& field_heading, int64_t now_ns) {
    SendGyroHeading(field_heading);

    // Always drain the NT4 queue so stale poses never linger across gate flips.
    const auto samples = fused_obs_sub_.ReadQueue();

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
      const RejectionReason reason =
          ValidateObservation(obs, now_us, &eff_std_devs);
      if (reason != RejectionReason::kNone) {
        ++rejected_count_;
        last_rejection_reason_ = reason;
        continue;
      }

      last_capture_time_us_ = obs.capture_time_us;
      ++accepted_count_;

      PoseEstimate est;
      est.pose3d = obs.ToPose3d();
      est.pose2d = est.pose3d.ToPose2d();
      est.timestamp_sec = obs.CaptureTimeSec();
      est.std_devs = eff_std_devs;
      est.ambiguity = obs.ambiguity;
      est.tag_count = obs.tag_count;
      est.tag_ids = obs.ActiveTagIds();
      est.source = obs.source;
      est.raw = obs;
      accepted.push_back(std::move(est));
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
        status.field_layout_hash == config_.expected_layout_hash;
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
