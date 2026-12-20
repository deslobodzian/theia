#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "theia/Types.hpp"
#include "theia/VisionObservation.hpp"
#include "theia/WireCodec.hpp"

#if !defined(THEIA_WPILIB_SHIM)
#include <wpi/nt/BooleanTopic.hpp>
#include <wpi/nt/DoubleTopic.hpp>
#include <wpi/nt/IntegerTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StringTopic.hpp>
#include <wpi/nt/StructTopic.hpp>
#include <wpi/nt/ntcore_cpp.hpp>
#include <wpi/units/time.hpp>
#endif

namespace theia {

// Per-camera NetworkTables 4 reader for topics under
// `<table_prefix>/<sanitized_camera_slug>/*`.
// Construct via TheiaVision::GetCamera("Front Left") and store as a member
// variable rather than recreating on every robot loop.
class TheiaCamera {
 public:
  TheiaCamera() = default;

  TheiaCamera(wpi::nt::NetworkTableInstance inst, std::string_view camera_name,
              Config config)
      : camera_name_(camera_name),
        topic_slug_(SanitizeTopicSegment(camera_name)),
        table_prefix_(NormalizeTablePrefix(config.table_prefix)),
        topic_prefix_(table_prefix_ + "/" + topic_slug_),
        config_(std::move(config)) {
    config_.table_prefix = table_prefix_;
    config_.expected_layout_hash = ToLowerAscii(config_.expected_layout_hash);
    wpi::nt::PubSubOptions obs_opts;
    obs_opts.pollStorage =
        config_.poll_storage > 0u ? config_.poll_storage : kDefaultPollStorage;

    obs_sub_ =
        inst.GetStructTopic<VisionObservation>(topic_prefix_ + "/observation")
            .Subscribe(VisionObservation{}, obs_opts);
    heartbeat_sub_ =
        inst.GetIntegerTopic(topic_prefix_ + "/heartbeat").Subscribe(0);
    healthy_sub_ =
        inst.GetBooleanTopic(topic_prefix_ + "/healthy").Subscribe(false);
    has_target_sub_ =
        inst.GetBooleanTopic(topic_prefix_ + "/has_target").Subscribe(false);
    pose_trust_sub_ =
        inst.GetStringTopic(topic_prefix_ + "/pose_trust").Subscribe("");
    tag_count_sub_ =
        inst.GetIntegerTopic(topic_prefix_ + "/tag_count").Subscribe(0);
    fps_sub_ = inst.GetDoubleTopic(topic_prefix_ + "/fps").Subscribe(0.0);
    latency_ms_sub_ =
        inst.GetDoubleTopic(topic_prefix_ + "/latency_ms").Subscribe(0.0);
    reproj_rms_px_sub_ =
        inst.GetDoubleTopic(topic_prefix_ + "/reproj_rms_px").Subscribe(0.0);
    ambiguity_sub_ =
        inst.GetDoubleTopic(topic_prefix_ + "/ambiguity").Subscribe(0.0);

    // Global source-lockout & layout-hash topics shared with TheiaVision so
    // per-camera fusion enforces the same competition safety gates.
    demo_sub_ = inst.GetBooleanTopic(table_prefix_ + "/demo").Subscribe(false);
    replay_sub_ =
        inst.GetBooleanTopic(table_prefix_ + "/replay").Subscribe(false);
    source_sub_ = inst.GetStringTopic(table_prefix_ + "/source").Subscribe("");
    layout_hash_sub_ =
        inst.GetStringTopic(table_prefix_ + "/field_layout_hash").Subscribe("");
  }

  TheiaCamera(wpi::nt::NetworkTableInstance inst, std::string_view camera_name,
              std::string_view table_prefix = kDefaultTablePrefix,
              unsigned int poll_storage = kDefaultPollStorage)
      : TheiaCamera(std::move(inst), camera_name,
                    Config{
                        .table_prefix = std::string(table_prefix),
                        .poll_storage = poll_storage,
                    }) {}

  TheiaCamera(const TheiaCamera&) = delete;
  TheiaCamera& operator=(const TheiaCamera&) = delete;
  TheiaCamera(TheiaCamera&&) = default;
  TheiaCamera& operator=(TheiaCamera&&) = default;

  const std::string& Name() const noexcept { return camera_name_; }
  const std::string& TopicSlug() const noexcept { return topic_slug_; }
  const std::string& TopicPrefix() const noexcept { return topic_prefix_; }

  bool IsHealthy() const { return healthy_sub_.Get(); }
  bool HasTarget() const { return has_target_sub_.Get(); }
  std::string PoseTrust() const { return pose_trust_sub_.Get(); }
  int32_t TagCount() const { return static_cast<int32_t>(tag_count_sub_.Get()); }
  double Fps() const { return fps_sub_.Get(); }
  double LatencyMs() const { return latency_ms_sub_.Get(); }
  double ReprojRmsPx() const { return reproj_rms_px_sub_.Get(); }
  double Ambiguity() const { return ambiguity_sub_.Get(); }
  int64_t Heartbeat() const { return heartbeat_sub_.Get(); }

  // Returns the most recently cached VisionObservation struct (unchecked).
  VisionObservation LatestObservation() const { return obs_sub_.Get(); }

  // Returns the latest VisionObservation only if the camera is healthy and the
  // observation passes competition safety gates: source lockout (rejecting
  // kDemo/kReplay unless allowed by Config), structural/finiteness/quaternion
  // checks, max_pose_z_m, max_single_tag_ambiguity, and stddev floors (clamping
  // when Config::clamp_std_devs is true). Otherwise fails closed with nullopt.
  std::optional<VisionObservation> LatestValidObservation() const {
    return LatestValidObservationImpl(/*check_time=*/false, 0);
  }

  // Same as LatestValidObservation(), plus enforces timestamp staleness and
  // future-skew bounds relative to `now_ns`.
  std::optional<VisionObservation> LatestValidObservation(
      wpi::units::nanosecond_t now_ns) const {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return std::nullopt;
    }
    return LatestValidObservationImpl(/*check_time=*/true, now_ns_i64);
  }

  // Drains queued per-camera VisionObservation updates since the previous call
  // without applying safety gates (raw diagnostic access).
  std::vector<VisionObservation> ReadObservationQueue() {
    const auto samples = obs_sub_.ReadQueue();
    std::vector<VisionObservation> out;
    out.reserve(samples.size());
    for (const auto& sample : samples) {
      out.push_back(sample.value);
    }
    return out;
  }

  // Samples `<prefix>/<slug>/heartbeat` and updates the per-camera liveness
  // watchdog without draining observations.
  void RefreshHeartbeat() { UpdateHeartbeatImpl(wpi::nt::Now()); }

  // Deterministic injectable-clock overload of RefreshHeartbeat().
  void RefreshHeartbeat(wpi::units::nanosecond_t now_ns) {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return;
    }
    UpdateHeartbeatImpl(now_ns_i64);
  }

  // Per-camera heartbeat liveness checks (true iff `<prefix>/<slug>/heartbeat`
  // advanced within config.heartbeat_timeout_ms).
  bool IsHeartbeatAlive(wpi::units::nanosecond_t now_ns) const noexcept {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return false;
    }
    return detail::IsHeartbeatAlive(now_ns_i64, config_.heartbeat_timeout_ms,
                                    last_heartbeat_value_,
                                    last_heartbeat_advance_ns_);
  }

  bool IsConnected(wpi::units::nanosecond_t now_ns) const noexcept {
    return IsHeartbeatAlive(now_ns);
  }

  bool IsConnected() const noexcept {
    return detail::IsHeartbeatAlive(wpi::nt::Now(),
                                    config_.heartbeat_timeout_ms,
                                    last_heartbeat_value_,
                                    last_heartbeat_advance_ns_);
  }

  bool LayoutMatchesExpected() const {
    return config_.expected_layout_hash.empty() ||
           ToLowerAscii(layout_hash_sub_.Get()) == config_.expected_layout_hash;
  }

  // Drains this camera's observation queue, enforces per-camera heartbeat &
  // health gates (including coprocessor quarantine), global source lockout &
  // layout-hash gates, strict monotonic capture timestamps, age/skew bounds,
  // finiteness, quaternion norm, airborne Z, single-tag ambiguity, and stddev
  // floors, and returns accepted PoseEstimates.
  //
  // NOTE: Feed EITHER TheiaVision::UpdatePoseEstimator() (fused multi-camera)
  // OR per-camera TheiaCamera::UpdatePoseEstimator() into a pose estimator —
  // never both, to avoid double-counting vision measurements.
  std::vector<PoseEstimate> PollEstimates() {
    return PollEstimatesImpl(wpi::nt::Now());
  }

  // Deterministic injectable-clock overload of PollEstimates().
  std::vector<PoseEstimate> PollEstimates(wpi::units::nanosecond_t now_ns) {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      const auto dropped = obs_sub_.ReadQueue();
      rejected_count_ += dropped.size();
      last_rejection_reason_ = RejectionReason::kNotConnected;
      return {};
    }
    return PollEstimatesImpl(now_ns_i64);
  }

  // Polls safety-gated per-camera pose estimates and feeds them into any
  // WPILib 2027 2D/3D or custom pose estimator exposing AddVisionMeasurement.
  // Returns the number of accepted vision measurements applied.
  //
  // NOTE: Feed EITHER TheiaVision::UpdatePoseEstimator() (fused) OR per-camera
  // TheiaCamera::UpdatePoseEstimator() into a pose estimator — never both.
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator) {
    return detail::ApplyEstimatesToEstimator(estimator, PollEstimates());
  }

  // Injectable-clock overload of UpdatePoseEstimator().
  template <typename Estimator>
    requires detail::VisionPoseEstimator<Estimator>
  size_t UpdatePoseEstimator(Estimator& estimator,
                             wpi::units::nanosecond_t now_ns) {
    return detail::ApplyEstimatesToEstimator(estimator, PollEstimates(now_ns));
  }

  const Config& GetConfig() const noexcept { return config_; }
  RejectionReason LastRejectionReason() const noexcept {
    return last_rejection_reason_;
  }
  uint64_t AcceptedCount() const noexcept { return accepted_count_; }
  uint64_t RejectedCount() const noexcept { return rejected_count_; }
  int64_t LatestHeartbeat() const noexcept { return last_heartbeat_value_; }

  void ResetDiagnostics() noexcept {
    accepted_count_ = 0;
    rejected_count_ = 0;
    last_rejection_reason_ = RejectionReason::kNone;
  }

  // Returns a complete per-camera health and telemetry snapshot.
  CameraStatus GetStatus() const {
    CameraStatus status;
    status.camera_name = camera_name_;
    status.topic_slug = topic_slug_;
    status.healthy = IsHealthy();
    status.has_target = HasTarget();
    status.pose_trust = PoseTrust();
    status.tag_count = TagCount();
    status.fps = Fps();
    status.latency_ms = LatencyMs();
    status.reproj_rms_px = ReprojRmsPx();
    status.ambiguity = Ambiguity();
    status.heartbeat = Heartbeat();
    return status;
  }

 private:
  void UpdateHeartbeatImpl(int64_t now_ns) {
    const int64_t hb = heartbeat_sub_.Get();
    if (hb > 0 && hb != last_heartbeat_value_) {
      if (hb < last_heartbeat_value_) {
        // Camera or server restarted (monotonic counter reset to 1): clear
        // duplicate-timestamp watermark so fresh frames are accepted cleanly.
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

  std::optional<VisionObservation> LatestValidObservationImpl(
      bool check_time, int64_t now_ns) const {
    if (!IsHealthy() || !IsTopicSourceAllowed() || !LayoutMatchesExpected()) {
      return std::nullopt;
    }
    VisionObservation obs = obs_sub_.Get();
    const int64_t now_us = check_time ? (now_ns / kNsPerUs) : 0;
    if (check_time && now_ns < 0) {
      return std::nullopt;
    }
    wpi::util::array<double, kPose2dStdDevCount> eff_std_devs{0.0, 0.0, 0.0};
    if (detail::ValidateObservation(obs, config_, check_time, now_us,
                                    /*check_monotonic=*/false, 0,
                                    &eff_std_devs) != RejectionReason::kNone) {
      return std::nullopt;
    }
    obs.std_x_m = eff_std_devs[0];
    obs.std_y_m = eff_std_devs[1];
    obs.std_yaw_rad = eff_std_devs[2];
    return obs;
  }

  std::vector<PoseEstimate> PollEstimatesImpl(int64_t now_ns) {
    // Always drain the NT4 queue so stale poses never linger across gate flips.
    const auto samples = obs_sub_.ReadQueue();

    UpdateHeartbeatImpl(now_ns);

    RejectionReason gate = RejectionReason::kNone;
    if (!detail::IsHeartbeatAlive(now_ns, config_.heartbeat_timeout_ms,
                                  last_heartbeat_value_,
                                  last_heartbeat_advance_ns_)) {
      gate = RejectionReason::kNotConnected;
    } else if (!IsHealthy()) {
      gate = RejectionReason::kUnhealthy;
    } else if (!IsTopicSourceAllowed()) {
      gate = RejectionReason::kDisallowedSource;
    } else if (!LayoutMatchesExpected()) {
      gate = RejectionReason::kLayoutHashMismatch;
    }

    if (gate != RejectionReason::kNone) {
      last_rejection_reason_ = gate;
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

  std::string camera_name_;
  std::string topic_slug_;
  std::string table_prefix_;
  std::string topic_prefix_;
  Config config_{};

  wpi::nt::StructSubscriber<VisionObservation> obs_sub_;
  wpi::nt::IntegerSubscriber heartbeat_sub_;
  wpi::nt::BooleanSubscriber healthy_sub_;
  wpi::nt::BooleanSubscriber has_target_sub_;
  wpi::nt::StringSubscriber pose_trust_sub_;
  wpi::nt::IntegerSubscriber tag_count_sub_;
  wpi::nt::DoubleSubscriber fps_sub_;
  wpi::nt::DoubleSubscriber latency_ms_sub_;
  wpi::nt::DoubleSubscriber reproj_rms_px_sub_;
  wpi::nt::DoubleSubscriber ambiguity_sub_;
  wpi::nt::BooleanSubscriber demo_sub_;
  wpi::nt::BooleanSubscriber replay_sub_;
  wpi::nt::StringSubscriber source_sub_;
  wpi::nt::StringSubscriber layout_hash_sub_;

  int64_t last_heartbeat_value_{0};
  int64_t last_heartbeat_advance_ns_{-1};
  int64_t last_capture_time_us_{0};
  uint64_t accepted_count_{0};
  uint64_t rejected_count_{0};
  RejectionReason last_rejection_reason_{RejectionReason::kNone};
};

}  // namespace theia
