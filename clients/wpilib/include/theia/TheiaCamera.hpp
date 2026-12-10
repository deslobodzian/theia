#pragma once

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
              std::string_view table_prefix = kDefaultTablePrefix,
              unsigned int poll_storage = kDefaultPollStorage)
      : camera_name_(camera_name),
        topic_slug_(SanitizeTopicSegment(camera_name)),
        topic_prefix_(NormalizeTablePrefix(table_prefix) + "/" + topic_slug_) {
    wpi::nt::PubSubOptions obs_opts;
    obs_opts.pollStorage =
        poll_storage > 0u ? poll_storage : kDefaultPollStorage;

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
  }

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

  // Returns the latest VisionObservation only if it passes structural,
  // finiteness, positive-stddev, ambiguity, quaternion, and known-source
  // checks; otherwise fails closed with std::nullopt.
  std::optional<VisionObservation> LatestValidObservation() const {
    const VisionObservation obs = obs_sub_.Get();
    if (!obs.valid || obs.capture_time_us <= 0 || obs.tag_count <= 0 ||
        !IsKnownObservationSource(obs.source)) {
      return std::nullopt;
    }
    if (!std::isfinite(obs.pose_x_m) || !std::isfinite(obs.pose_y_m) ||
        !std::isfinite(obs.pose_z_m) || !std::isfinite(obs.pose_qw) ||
        !std::isfinite(obs.pose_qx) || !std::isfinite(obs.pose_qy) ||
        !std::isfinite(obs.pose_qz) || !std::isfinite(obs.std_x_m) ||
        !std::isfinite(obs.std_y_m) || !std::isfinite(obs.std_yaw_rad) ||
        !std::isfinite(obs.ambiguity) || obs.std_x_m <= 0.0 ||
        obs.std_y_m <= 0.0 || obs.std_yaw_rad <= 0.0 || obs.ambiguity < 0.0) {
      return std::nullopt;
    }
    const double qnorm_sq =
        obs.pose_qw * obs.pose_qw + obs.pose_qx * obs.pose_qx +
        obs.pose_qy * obs.pose_qy + obs.pose_qz * obs.pose_qz;
    if (!std::isfinite(qnorm_sq) || qnorm_sq < kMinQuaternionNormSq) {
      return std::nullopt;
    }
    return obs;
  }

  // Drains queued per-camera VisionObservation updates since the previous call.
  std::vector<VisionObservation> ReadObservationQueue() {
    const auto samples = obs_sub_.ReadQueue();
    std::vector<VisionObservation> out;
    out.reserve(samples.size());
    for (const auto& sample : samples) {
      out.push_back(sample.value);
    }
    return out;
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
  std::string camera_name_;
  std::string topic_slug_;
  std::string topic_prefix_;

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
};

}  // namespace theia
