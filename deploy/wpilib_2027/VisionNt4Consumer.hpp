#pragma once

// Single-file WPILib 2027 (SystemCore) C++23 NT4.1 consumer for frc-vision.
// Subscribes to atomic `struct:VisionObservation` (134-byte packed wire struct),
// `<prefix>/heartbeat` (250 ms liveness watchdog with server-restart recovery),
// `<prefix>/healthy`, `<prefix>/demo`, `<prefix>/replay`, `<prefix>/source`,
// `<prefix>/fused/disagreement_alert`, and field layout identity topics, and
// streams robot heading on `<prefix>/gyro_rotation2d` with keepDuplicates=true.
//
// NOTE (WPILib 2027 SDK verification): Header paths and `wpi::*` symbol names
// follow the published WPILib 2027 (SystemCore) C++23 namespace layout, but CI
// currently compiles this file against an in-repo `VISION_WPILIB_2027_SHIM`
// plus real `pyntcore` wire bytes rather than official WPILib 2027 C++ headers.
// Verify include paths against your WPILib 2027 toolchain release when copying
// into a robot project.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>

#if !defined(VISION_WPILIB_2027_SHIM)
#include <wpi/array.hpp>
#include <wpi/math/estimator/SwerveDrivePoseEstimator.hpp>
#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/math/geometry/Quaternion.hpp>
#include <wpi/math/geometry/Rotation2d.hpp>
#include <wpi/math/geometry/Rotation3d.hpp>
#include <wpi/math/geometry/Translation3d.hpp>
#include <wpi/nt/BooleanTopic.hpp>
#include <wpi/nt/IntegerTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/NetworkTableValue.hpp>
#include <wpi/nt/StringTopic.hpp>
#include <wpi/nt/StructTopic.hpp>
#include <wpi/units/length.hpp>
#include <wpi/units/time.hpp>
#include <wpi/util/struct/Struct.hpp>
#endif

namespace vision::wpilib2027 {

enum class ObservationSource : uint8_t {
  kLive = 0,
  kDemo = 1,
  kReplay = 2,
};

struct VisionObservation {
  int64_t capture_time_us{0};
  double pose_x_m{0.0};
  double pose_y_m{0.0};
  double pose_z_m{0.0};
  double pose_qw{1.0};
  double pose_qx{0.0};
  double pose_qy{0.0};
  double pose_qz{0.0};
  double std_x_m{0.0};
  double std_y_m{0.0};
  double std_yaw_rad{0.0};
  double ambiguity{0.0};
  int32_t tag_count{0};
  std::array<int32_t, 8> tag_ids{};
  bool valid{false};
  ObservationSource source{ObservationSource::kLive};

  static constexpr size_t kMaxTags = 8;
  static constexpr size_t kWireBytes = 134;
  static constexpr std::string_view kStructSchema =
      "int64 capture_time_us;double pose_x_m;double pose_y_m;double pose_z_m;"
      "double pose_qw;double pose_qx;double pose_qy;double pose_qz;"
      "double std_x_m;double std_y_m;double std_yaw_rad;double ambiguity;"
      "int32 tag_count;int32 tag_ids[8];bool valid;uint8 source";

  // Converts NT4 wire microsecond timestamp to WPILib 2027 nanoseconds.
  constexpr int64_t CaptureTimeNsInt64() const noexcept {
    if (capture_time_us > std::numeric_limits<int64_t>::max() / 1'000LL) {
      return std::numeric_limits<int64_t>::max();
    }
    if (capture_time_us < std::numeric_limits<int64_t>::min() / 1'000LL) {
      return std::numeric_limits<int64_t>::min();
    }
    return capture_time_us * 1'000LL;
  }

  constexpr wpi::units::nanosecond_t CaptureTimeNs() const noexcept {
    return wpi::units::nanosecond_t{static_cast<double>(CaptureTimeNsInt64())};
  }

  // Helper for SwerveDrivePoseEstimator::AddVisionMeasurement timestamps.
  constexpr wpi::units::second_t CaptureTimeSec() const noexcept {
    return wpi::units::second_t{static_cast<double>(capture_time_us) * 1e-6};
  }

  wpi::math::Pose3d ToPose3d() const noexcept {
    return wpi::math::Pose3d{
        wpi::math::Translation3d{wpi::units::meter_t{pose_x_m},
                                 wpi::units::meter_t{pose_y_m},
                                 wpi::units::meter_t{pose_z_m}},
        wpi::math::Rotation3d{
            wpi::math::Quaternion{pose_qw, pose_qx, pose_qy, pose_qz}}};
  }

  wpi::math::Pose2d ToPose2d() const noexcept {
    return ToPose3d().ToPose2d();
  }
};

static_assert(8 + 56 + 24 + 8 + 4 + 32 + 1 + 1 == 134);
static_assert(VisionObservation::kWireBytes == 134);

namespace detail {

inline void WriteLeI64(uint8_t* dst, int64_t v) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
  }
}

inline int64_t ReadLeI64(const uint8_t* src) noexcept {
  uint64_t bits = 0;
  for (size_t i = 0; i < 8; ++i) {
    bits |= static_cast<uint64_t>(src[i]) << (i * 8);
  }
  int64_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void WriteLeI32(uint8_t* dst, int32_t v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < 4; ++i) {
    dst[i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
  }
}

inline int32_t ReadLeI32(const uint8_t* src) noexcept {
  uint32_t bits = 0;
  for (size_t i = 0; i < 4; ++i) {
    bits |= static_cast<uint32_t>(src[i]) << (i * 8);
  }
  int32_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void WriteLeDouble(uint8_t* dst, double v) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
  }
}

inline double ReadLeDouble(const uint8_t* src) noexcept {
  uint64_t bits = 0;
  for (size_t i = 0; i < 8; ++i) {
    bits |= static_cast<uint64_t>(src[i]) << (i * 8);
  }
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline std::string NormalizePrefix(std::string_view prefix) {
  std::string out(prefix);
  if (out.empty()) return "/vision";
  if (out.front() != '/') out.insert(out.begin(), '/');
  while (out.size() > 1 && out.back() == '/') out.pop_back();
  return out;
}

}  // namespace detail

struct VisionNt4ConsumerConfig {
  std::string table_prefix{"/vision"};
  // Heartbeat must advance at least once within 250 ms to be considered live.
  int64_t heartbeat_timeout_ns{250'000'000LL};
  // Observations older than 500 ms are rejected.
  int64_t max_observation_age_us{500'000LL};
  // Maximum tolerated future timestamp skew from NT4 clock jitter.
  int64_t max_future_skew_us{50'000LL};
  // Optional 16-char lowercase hex field layout hash prefix matching
  // `<prefix>/field_layout_hash` (FieldLayout::layout_hash_short() /
  // `/api/state` field.layout_hash — NOT the full 64-char `layout_sha256`).
  // When non-empty, mismatched layouts are gated off.
  std::string expected_layout_hash;
  // Minimum accepted standard deviations to prevent degenerate near-zero
  // variances from pinning the Kalman filter to a single bad measurement.
  double min_xy_std_m{0.01};
  double min_yaw_std_rad{0.005};
};

}  // namespace vision::wpilib2027

template <>
struct wpi::util::Struct<vision::wpilib2027::VisionObservation> {
  static constexpr std::string_view GetTypeName() {
    return "VisionObservation";
  }

  static constexpr size_t GetSize() {
    return vision::wpilib2027::VisionObservation::kWireBytes;
  }

  static constexpr std::string_view GetSchema() {
    return vision::wpilib2027::VisionObservation::kStructSchema;
  }

  static vision::wpilib2027::VisionObservation Unpack(
      std::span<const uint8_t> data) {
    vision::wpilib2027::VisionObservation obs;
    if (data.size() < vision::wpilib2027::VisionObservation::kWireBytes) {
      return obs;
    }
    const uint8_t* p = data.data();
    obs.capture_time_us = vision::wpilib2027::detail::ReadLeI64(p + 0);
    obs.pose_x_m = vision::wpilib2027::detail::ReadLeDouble(p + 8);
    obs.pose_y_m = vision::wpilib2027::detail::ReadLeDouble(p + 16);
    obs.pose_z_m = vision::wpilib2027::detail::ReadLeDouble(p + 24);
    obs.pose_qw = vision::wpilib2027::detail::ReadLeDouble(p + 32);
    obs.pose_qx = vision::wpilib2027::detail::ReadLeDouble(p + 40);
    obs.pose_qy = vision::wpilib2027::detail::ReadLeDouble(p + 48);
    obs.pose_qz = vision::wpilib2027::detail::ReadLeDouble(p + 56);
    obs.std_x_m = vision::wpilib2027::detail::ReadLeDouble(p + 64);
    obs.std_y_m = vision::wpilib2027::detail::ReadLeDouble(p + 72);
    obs.std_yaw_rad = vision::wpilib2027::detail::ReadLeDouble(p + 80);
    obs.ambiguity = vision::wpilib2027::detail::ReadLeDouble(p + 88);
    obs.tag_count = vision::wpilib2027::detail::ReadLeI32(p + 96);
    for (size_t i = 0; i < vision::wpilib2027::VisionObservation::kMaxTags;
         ++i) {
      obs.tag_ids[i] =
          vision::wpilib2027::detail::ReadLeI32(p + 100 + i * sizeof(int32_t));
    }
    obs.valid = (p[132] != 0);
    obs.source = static_cast<vision::wpilib2027::ObservationSource>(p[133]);
    return obs;
  }

  static void Pack(std::span<uint8_t> data,
                   const vision::wpilib2027::VisionObservation& value) {
    if (data.size() < vision::wpilib2027::VisionObservation::kWireBytes) {
      return;
    }
    uint8_t* p = data.data();
    vision::wpilib2027::detail::WriteLeI64(p + 0, value.capture_time_us);
    vision::wpilib2027::detail::WriteLeDouble(p + 8, value.pose_x_m);
    vision::wpilib2027::detail::WriteLeDouble(p + 16, value.pose_y_m);
    vision::wpilib2027::detail::WriteLeDouble(p + 24, value.pose_z_m);
    vision::wpilib2027::detail::WriteLeDouble(p + 32, value.pose_qw);
    vision::wpilib2027::detail::WriteLeDouble(p + 40, value.pose_qx);
    vision::wpilib2027::detail::WriteLeDouble(p + 48, value.pose_qy);
    vision::wpilib2027::detail::WriteLeDouble(p + 56, value.pose_qz);
    vision::wpilib2027::detail::WriteLeDouble(p + 64, value.std_x_m);
    vision::wpilib2027::detail::WriteLeDouble(p + 72, value.std_y_m);
    vision::wpilib2027::detail::WriteLeDouble(p + 80, value.std_yaw_rad);
    vision::wpilib2027::detail::WriteLeDouble(p + 88, value.ambiguity);
    vision::wpilib2027::detail::WriteLeI32(p + 96, value.tag_count);
    for (size_t i = 0; i < vision::wpilib2027::VisionObservation::kMaxTags;
         ++i) {
      vision::wpilib2027::detail::WriteLeI32(p + 100 + i * sizeof(int32_t),
                                             value.tag_ids[i]);
    }
    p[132] = value.valid ? 1u : 0u;
    p[133] = static_cast<uint8_t>(value.source);
  }
};

namespace vision::wpilib2027 {

class VisionNt4Consumer {
 public:
  explicit VisionNt4Consumer(
      wpi::nt::NetworkTableInstance inst =
          wpi::nt::NetworkTableInstance::GetDefault(),
      VisionNt4ConsumerConfig config = {})
      : inst_(std::move(inst)), config_(std::move(config)) {
    const std::string prefix = detail::NormalizePrefix(config_.table_prefix);

    wpi::nt::PubSubOptions obs_opts;
    obs_opts.pollStorage = 8;
    fused_obs_sub_ =
        inst_.GetStructTopic<VisionObservation>(prefix + "/fused/observation")
            .Subscribe(VisionObservation{}, obs_opts);

    heartbeat_sub_ = inst_.GetIntegerTopic(prefix + "/heartbeat").Subscribe(0);
    healthy_sub_ = inst_.GetBooleanTopic(prefix + "/healthy").Subscribe(false);
    demo_sub_ = inst_.GetBooleanTopic(prefix + "/demo").Subscribe(false);
    replay_sub_ = inst_.GetBooleanTopic(prefix + "/replay").Subscribe(false);
    source_sub_ = inst_.GetStringTopic(prefix + "/source").Subscribe("");
    disagreement_alert_sub_ =
        inst_.GetBooleanTopic(prefix + "/fused/disagreement_alert")
            .Subscribe(false);
    layout_hash_sub_ =
        inst_.GetStringTopic(prefix + "/field_layout_hash").Subscribe("");
    layout_version_sub_ =
        inst_.GetStringTopic(prefix + "/field_layout_version").Subscribe("");

    // keepDuplicates = true refreshes GyroHistoryBuffer even when stationary.
    wpi::nt::PubSubOptions gyro_opts;
    gyro_opts.keepDuplicates = true;
    gyro_pub_ =
        inst_.GetStructTopic<wpi::math::Rotation2d>(prefix + "/gyro_rotation2d")
            .Publish(gyro_opts);
  }

  // Publishes field-relative gyro heading, checks heartbeat/health/disagreement,
  // drains the observation queue, and feeds valid observations to the pose
  // estimator. Returns the number of accepted measurements.
  template <size_t NumModules>
  size_t Periodic(wpi::math::SwerveDrivePoseEstimator<NumModules>& estimator,
                  const wpi::math::Rotation2d& field_heading,
                  wpi::units::nanosecond_t now_ns) {
    gyro_pub_.Set(field_heading);
    inst_.Flush();

    // Always drain queue so stale poses never linger across gating toggles.
    const auto samples = fused_obs_sub_.ReadQueue();

    const int64_t now_ns_i64 = static_cast<int64_t>(now_ns.value());
    const int64_t hb = heartbeat_sub_.Get();
    if (hb > 0 && hb != last_heartbeat_value_) {
      if (hb < last_heartbeat_value_) {
        // Mid-match vision_server restart (monotonic counter reset to 1):
        // clear duplicate-timestamp watermark so fresh post-restart frames are
        // accepted immediately (still bounded by age/skew checks below).
        last_capture_time_us_ = 0;
      }
      last_heartbeat_value_ = hb;
      last_heartbeat_advance_ns_ = now_ns_i64;
    }

    if (!IsHealthy() || !IsLiveSource() || !IsHeartbeatAlive(now_ns) ||
        HasDisagreementAlert()) {
      return 0;
    }
    if (!config_.expected_layout_hash.empty() &&
        LayoutHash() != config_.expected_layout_hash) {
      return 0;
    }

    const int64_t now_us = now_ns_i64 / 1'000LL;
    size_t accepted = 0;

    for (const auto& sample : samples) {
      const VisionObservation& obs = sample.value;
      if (!obs.valid || obs.source != ObservationSource::kLive ||
          obs.capture_time_us <= 0 || obs.tag_count <= 0) {
        continue;
      }
      if (obs.capture_time_us <= last_capture_time_us_) continue;

      const int64_t age_us = now_us - obs.capture_time_us;
      if (age_us > config_.max_observation_age_us ||
          age_us < -config_.max_future_skew_us) {
        continue;
      }

      if (!std::isfinite(obs.pose_x_m) || !std::isfinite(obs.pose_y_m) ||
          !std::isfinite(obs.pose_z_m) || !std::isfinite(obs.pose_qw) ||
          !std::isfinite(obs.pose_qx) || !std::isfinite(obs.pose_qy) ||
          !std::isfinite(obs.pose_qz) || !std::isfinite(obs.std_x_m) ||
          !std::isfinite(obs.std_y_m) || !std::isfinite(obs.std_yaw_rad) ||
          obs.std_x_m < config_.min_xy_std_m ||
          obs.std_y_m < config_.min_xy_std_m ||
          obs.std_yaw_rad < config_.min_yaw_std_rad) {
        continue;
      }

      const double qnorm_sq = obs.pose_qw * obs.pose_qw +
                              obs.pose_qx * obs.pose_qx +
                              obs.pose_qy * obs.pose_qy +
                              obs.pose_qz * obs.pose_qz;
      if (!std::isfinite(qnorm_sq) || qnorm_sq < 1e-12) {
        continue;
      }

      last_capture_time_us_ = obs.capture_time_us;
      estimator.AddVisionMeasurement(
          obs.ToPose2d(), obs.CaptureTimeSec(),
          wpi::array<double, 3>{obs.std_x_m, obs.std_y_m, obs.std_yaw_rad});
      ++accepted;
      ++accepted_count_;
    }

    return accepted;
  }

  template <size_t NumModules>
  size_t Periodic(wpi::math::SwerveDrivePoseEstimator<NumModules>& estimator,
                  const wpi::math::Rotation2d& field_heading) {
    return Periodic(
        estimator, field_heading,
        wpi::units::nanosecond_t{static_cast<double>(wpi::nt::Now() * 1'000LL)});
  }

  bool IsHeartbeatAlive(wpi::units::nanosecond_t now_ns) const noexcept {
    if (last_heartbeat_value_ <= 0 || last_heartbeat_advance_ns_ < 0) {
      return false;
    }
    const int64_t now_ns_i64 = static_cast<int64_t>(now_ns.value());
    const int64_t elapsed_ns = now_ns_i64 - last_heartbeat_advance_ns_;
    return elapsed_ns >= 0 && elapsed_ns <= config_.heartbeat_timeout_ns;
  }

  bool IsHealthy() const { return healthy_sub_.Get(); }
  bool IsDemoMode() const { return demo_sub_.Get(); }
  bool IsReplayMode() const { return replay_sub_.Get(); }
  std::string Source() const { return source_sub_.Get(); }
  bool IsLiveSource() const {
    if (demo_sub_.Get() || replay_sub_.Get()) return false;
    const std::string src = source_sub_.Get();
    return src.empty() || src == "live";
  }
  bool HasDisagreementAlert() const { return disagreement_alert_sub_.Get(); }
  std::string LayoutHash() const { return layout_hash_sub_.Get(); }
  std::string LayoutVersion() const { return layout_version_sub_.Get(); }
  int64_t LatestHeartbeat() const noexcept { return last_heartbeat_value_; }
  size_t AcceptedCount() const noexcept { return accepted_count_; }

 private:
  wpi::nt::NetworkTableInstance inst_;
  VisionNt4ConsumerConfig config_;

  wpi::nt::StructSubscriber<VisionObservation> fused_obs_sub_;
  wpi::nt::IntegerSubscriber heartbeat_sub_;
  wpi::nt::BooleanSubscriber healthy_sub_;
  wpi::nt::BooleanSubscriber demo_sub_;
  wpi::nt::BooleanSubscriber replay_sub_;
  wpi::nt::StringSubscriber source_sub_;
  wpi::nt::BooleanSubscriber disagreement_alert_sub_;
  wpi::nt::StringSubscriber layout_hash_sub_;
  wpi::nt::StringSubscriber layout_version_sub_;
  wpi::nt::StructPublisher<wpi::math::Rotation2d> gyro_pub_;

  int64_t last_heartbeat_value_{0};
  int64_t last_heartbeat_advance_ns_{-1};
  int64_t last_capture_time_us_{0};
  size_t accepted_count_{0};
};

}  // namespace vision::wpilib2027
