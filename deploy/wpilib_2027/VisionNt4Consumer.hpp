#pragma once

// Single-file WPILib 2027 (SystemCore) C++23 NT4.1 consumer for frc-vision.
// Subscribes to atomic `struct:VisionObservation` (134-byte packed wire struct),
// `<prefix>/heartbeat` (250 ms liveness watchdog with server-restart recovery),
// `<prefix>/healthy`, `<prefix>/demo`, `<prefix>/replay`, `<prefix>/source`,
// `<prefix>/fused/disagreement_alert`, and field layout identity topics, and
// streams robot heading on `<prefix>/gyro_rotation2d` with keepDuplicates=true.
//
// Verified to compile cleanly with -std=c++23 -Wall -Wextra -Werror against
// official WPILib 2027 (2027_alpha7 / 2027.0.0-alpha-8) C++ SDK headers.
// In-repo unit and pyntcore-interop tests define VISION_WPILIB_2027_SHIM to
// exercise the consumer without bundling the full WPILib SDK in Bazel.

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
#include <vector>

#if !defined(VISION_WPILIB_2027_SHIM)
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
#include <wpi/nt/ntcore_cpp.hpp>
#include <wpi/units/length.hpp>
#include <wpi/units/time.hpp>
#include <wpi/util/array.hpp>
#include <wpi/util/struct/Struct.hpp>
#endif

namespace vision::wpilib2027 {

// Exact SI time-unit conversion factors (standalone header; no vision::core include).
inline constexpr int64_t kNsPerUs = 1'000LL;
inline constexpr int64_t kNsPerMs = 1'000'000LL;
inline constexpr int64_t kUsPerMs = 1'000LL;
inline constexpr double kSecondsPerUs = 1e-6;

// Default VisionNt4Consumer liveness, staleness, clock-skew, stddev floor,
// subscriber queue depth, and quaternion validity thresholds.
inline constexpr int64_t kDefaultHeartbeatTimeoutNs = 250LL * kNsPerMs;
// Matches vision::kStaleFrameThresholdMs (500 ms).
inline constexpr int64_t kDefaultMaxObservationAgeUs = 500LL * kUsPerMs;
inline constexpr int64_t kDefaultMaxFutureSkewUs = 50LL * kUsPerMs;
inline constexpr double kDefaultMinXyStdM = 0.01;
inline constexpr double kDefaultMinYawStdRad = 0.005;
// Matches vision::kDefaultMaxSingleTagAmbiguity (0.25 IPPE ambiguity ratio).
inline constexpr double kDefaultMaxSingleTagAmbiguity = 0.25;
// Matches theia::kDefaultMaxPoseZM (0.75 m airborne/flipped Z gate).
inline constexpr double kDefaultMaxPoseZM = 0.75;
inline constexpr unsigned int kDefaultPollStorage = 8u;
inline constexpr double kMinQuaternionNormSq = 1e-12;

enum class ObservationSource : uint8_t {
  kLive = 0,
  kDemo = 1,
  kReplay = 2,
};

struct VisionObservation {
  static constexpr size_t kMaxTags = 8;
  static constexpr size_t kOffsetCaptureTimeUs = 0;
  static constexpr size_t kOffsetPoseXM =
      kOffsetCaptureTimeUs + sizeof(int64_t);
  static constexpr size_t kOffsetPoseYM = kOffsetPoseXM + sizeof(double);
  static constexpr size_t kOffsetPoseZM = kOffsetPoseYM + sizeof(double);
  static constexpr size_t kOffsetPoseQw = kOffsetPoseZM + sizeof(double);
  static constexpr size_t kOffsetPoseQx = kOffsetPoseQw + sizeof(double);
  static constexpr size_t kOffsetPoseQy = kOffsetPoseQx + sizeof(double);
  static constexpr size_t kOffsetPoseQz = kOffsetPoseQy + sizeof(double);
  static constexpr size_t kOffsetStdXM = kOffsetPoseQz + sizeof(double);
  static constexpr size_t kOffsetStdYM = kOffsetStdXM + sizeof(double);
  static constexpr size_t kOffsetStdYawRad = kOffsetStdYM + sizeof(double);
  static constexpr size_t kOffsetAmbiguity = kOffsetStdYawRad + sizeof(double);
  static constexpr size_t kOffsetTagCount = kOffsetAmbiguity + sizeof(double);
  static constexpr size_t kOffsetTagIds = kOffsetTagCount + sizeof(int32_t);
  static constexpr size_t kOffsetValid =
      kOffsetTagIds + kMaxTags * sizeof(int32_t);
  static constexpr size_t kOffsetSource = kOffsetValid + sizeof(uint8_t);
  static constexpr size_t kWireBytes = kOffsetSource + sizeof(uint8_t);
  static constexpr std::string_view kStructSchema =
      "int64 capture_time_us;double pose_x_m;double pose_y_m;double pose_z_m;"
      "double pose_qw;double pose_qx;double pose_qy;double pose_qz;"
      "double std_x_m;double std_y_m;double std_yaw_rad;double ambiguity;"
      "int32 tag_count;int32 tag_ids[8];bool valid;uint8 source";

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
  // Unused trailing slots are padded with -1 so valid AprilTag ID 0 is unambiguous.
  std::array<int32_t, kMaxTags> tag_ids{-1, -1, -1, -1, -1, -1, -1, -1};
  bool valid{false};
  ObservationSource source{ObservationSource::kLive};

  // Extracts non-negative AprilTag IDs (>= 0, preserving Tag 0) up to
  // min(tag_count, kMaxTags).
  std::vector<int32_t> ActiveTagIds() const {
    std::vector<int32_t> ids;
    if (tag_count <= 0) {
      return ids;
    }
    const size_t limit = std::min(static_cast<size_t>(tag_count), kMaxTags);
    ids.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
      if (tag_ids[i] >= 0) {
        ids.push_back(tag_ids[i]);
      }
    }
    return ids;
  }

  // Converts NT4 wire microsecond timestamp to WPILib 2027 nanoseconds.
  constexpr int64_t CaptureTimeNsInt64() const noexcept {
    if (capture_time_us > std::numeric_limits<int64_t>::max() / kNsPerUs) {
      return std::numeric_limits<int64_t>::max();
    }
    if (capture_time_us < std::numeric_limits<int64_t>::min() / kNsPerUs) {
      return std::numeric_limits<int64_t>::min();
    }
    return capture_time_us * kNsPerUs;
  }

  constexpr wpi::units::nanosecond_t CaptureTimeNs() const noexcept {
    return wpi::units::nanosecond_t{static_cast<double>(CaptureTimeNsInt64())};
  }

  // Helper for SwerveDrivePoseEstimator::AddVisionMeasurement timestamps.
  constexpr wpi::units::second_t CaptureTimeSec() const noexcept {
    return wpi::units::second_t{static_cast<double>(capture_time_us) *
                                kSecondsPerUs};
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

// Verify packed 134-byte wire layout matches adapters/networktables/nt4_wire.hpp.
static_assert(VisionObservation::kOffsetCaptureTimeUs == 0);
static_assert(VisionObservation::kOffsetPoseXM == 8);
static_assert(VisionObservation::kOffsetPoseYM == 16);
static_assert(VisionObservation::kOffsetPoseZM == 24);
static_assert(VisionObservation::kOffsetPoseQw == 32);
static_assert(VisionObservation::kOffsetPoseQx == 40);
static_assert(VisionObservation::kOffsetPoseQy == 48);
static_assert(VisionObservation::kOffsetPoseQz == 56);
static_assert(VisionObservation::kOffsetStdXM == 64);
static_assert(VisionObservation::kOffsetStdYM == 72);
static_assert(VisionObservation::kOffsetStdYawRad == 80);
static_assert(VisionObservation::kOffsetAmbiguity == 88);
static_assert(VisionObservation::kOffsetTagCount == 96);
static_assert(VisionObservation::kOffsetTagIds == 100);
static_assert(VisionObservation::kOffsetValid == 132);
static_assert(VisionObservation::kOffsetSource == 133);
static_assert(VisionObservation::kWireBytes == 134);

namespace detail {

inline constexpr unsigned kBitsPerByte = 8u;
inline constexpr uint8_t kByteMask = 0xFFu;

inline void WriteLeI64(uint8_t* dst, int64_t v) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < sizeof(bits); ++i) {
    dst[i] = static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask);
  }
}

inline int64_t ReadLeI64(const uint8_t* src) noexcept {
  uint64_t bits = 0;
  for (size_t i = 0; i < sizeof(bits); ++i) {
    bits |= static_cast<uint64_t>(src[i]) << (i * kBitsPerByte);
  }
  int64_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void WriteLeI32(uint8_t* dst, int32_t v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < sizeof(bits); ++i) {
    dst[i] = static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask);
  }
}

inline int32_t ReadLeI32(const uint8_t* src) noexcept {
  uint32_t bits = 0;
  for (size_t i = 0; i < sizeof(bits); ++i) {
    bits |= static_cast<uint32_t>(src[i]) << (i * kBitsPerByte);
  }
  int32_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void WriteLeDouble(uint8_t* dst, double v) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < sizeof(bits); ++i) {
    dst[i] = static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask);
  }
}

inline double ReadLeDouble(const uint8_t* src) noexcept {
  uint64_t bits = 0;
  for (size_t i = 0; i < sizeof(bits); ++i) {
    bits |= static_cast<uint64_t>(src[i]) << (i * kBitsPerByte);
  }
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline std::string NormalizePrefix(std::string_view prefix) {
  while (!prefix.empty() && prefix.front() == '/') {
    prefix.remove_prefix(1);
  }
  while (!prefix.empty() && prefix.back() == '/') {
    prefix.remove_suffix(1);
  }
  if (prefix.empty()) return "/vision";
  std::string out;
  out.reserve(prefix.size() + 1);
  out.push_back('/');
  out.append(prefix);
  return out;
}

inline std::string ToLowerAscii(std::string_view input) {
  std::string out(input.size(), '\0');
  for (size_t i = 0; i < input.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(input[i]);
    out[i] = (ch >= 'A' && ch <= 'Z')
                 ? static_cast<char>(ch - 'A' + 'a')
                 : static_cast<char>(ch);
  }
  return out;
}

// Safely converts a non-negative double-valued nanosecond_t to int64_t without
// UB on non-finite, negative, or out-of-range values.
inline bool TryNanosecondsToInt64(wpi::units::nanosecond_t t,
                                  int64_t* out_ns) noexcept {
  const double raw = t.value();
  constexpr double kMaxI64ExclusiveAsDouble = 9223372036854775808.0;
  if (!std::isfinite(raw) || raw < 0.0 || raw >= kMaxI64ExclusiveAsDouble) {
    return false;
  }
  *out_ns = static_cast<int64_t>(raw);
  return true;
}

#if defined(VISION_WPILIB_2027_SHIM)
using StdDevArray3 = wpi::array<double, 3>;
inline int64_t CurrentNtNowNs() noexcept { return wpi::nt::Now() * kNsPerUs; }
inline double RotationRadians(const wpi::math::Rotation2d& r) noexcept {
  return r.Radians();
}
#else
using StdDevArray3 = wpi::util::array<double, 3>;
// In WPILib 2027 (SystemCore), wpi::nt::Now() already returns nanoseconds.
inline int64_t CurrentNtNowNs() noexcept { return wpi::nt::Now(); }
inline double RotationRadians(const wpi::math::Rotation2d& r) noexcept {
  return r.Radians().value();
}
#endif

}  // namespace detail

struct VisionNt4ConsumerConfig {
  std::string table_prefix{"/vision"};
  // Heartbeat must advance at least once within 250 ms to be considered live.
  int64_t heartbeat_timeout_ns{kDefaultHeartbeatTimeoutNs};
  // Observations older than 500 ms are rejected.
  int64_t max_observation_age_us{kDefaultMaxObservationAgeUs};
  // Maximum tolerated future timestamp skew from NT4 clock jitter.
  int64_t max_future_skew_us{kDefaultMaxFutureSkewUs};
  // Optional 16-char lowercase hex field layout hash prefix matching
  // `<prefix>/field_layout_hash` (FieldLayout::layout_hash_short() /
  // `/api/state` field.layout_hash — NOT the full 64-char `layout_sha256`).
  // When non-empty, mismatched layouts are gated off.
  std::string expected_layout_hash;
  // Minimum accepted standard deviations to prevent degenerate near-zero
  // variances from pinning the Kalman filter to a single bad measurement.
  double min_xy_std_m{kDefaultMinXyStdM};
  double min_yaw_std_rad{kDefaultMinYawStdRad};
  // Maximum accepted IPPE pose ambiguity ratio for single-tag observations.
  // Non-finite or negative ambiguity values are always rejected.
  double max_single_tag_ambiguity{kDefaultMaxSingleTagAmbiguity};
  // Maximum accepted |pose_z_m| (meters) to reject airborne or flipped 3D
  // solves on a planar FRC field. Set <= 0.0 to disable.
  double max_pose_z_m{kDefaultMaxPoseZM};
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
    using Obs = vision::wpilib2027::VisionObservation;
    Obs obs;
    if (data.size() < Obs::kWireBytes) {
      return obs;
    }
    const uint8_t* p = data.data();
    obs.capture_time_us =
        vision::wpilib2027::detail::ReadLeI64(p + Obs::kOffsetCaptureTimeUs);
    obs.pose_x_m =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseXM);
    obs.pose_y_m =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseYM);
    obs.pose_z_m =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseZM);
    obs.pose_qw =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseQw);
    obs.pose_qx =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseQx);
    obs.pose_qy =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseQy);
    obs.pose_qz =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetPoseQz);
    obs.std_x_m =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetStdXM);
    obs.std_y_m =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetStdYM);
    obs.std_yaw_rad =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetStdYawRad);
    obs.ambiguity =
        vision::wpilib2027::detail::ReadLeDouble(p + Obs::kOffsetAmbiguity);
    obs.tag_count =
        vision::wpilib2027::detail::ReadLeI32(p + Obs::kOffsetTagCount);
    for (size_t i = 0; i < Obs::kMaxTags; ++i) {
      obs.tag_ids[i] = vision::wpilib2027::detail::ReadLeI32(
          p + Obs::kOffsetTagIds + i * sizeof(int32_t));
    }
    obs.valid = (p[Obs::kOffsetValid] != 0);
    obs.source = static_cast<vision::wpilib2027::ObservationSource>(
        p[Obs::kOffsetSource]);
    return obs;
  }

  static void Pack(std::span<uint8_t> data,
                   const vision::wpilib2027::VisionObservation& value) {
    using Obs = vision::wpilib2027::VisionObservation;
    if (data.size() < Obs::kWireBytes) {
      return;
    }
    uint8_t* p = data.data();
    vision::wpilib2027::detail::WriteLeI64(p + Obs::kOffsetCaptureTimeUs,
                                           value.capture_time_us);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseXM,
                                              value.pose_x_m);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseYM,
                                              value.pose_y_m);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseZM,
                                              value.pose_z_m);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseQw,
                                              value.pose_qw);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseQx,
                                              value.pose_qx);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseQy,
                                              value.pose_qy);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetPoseQz,
                                              value.pose_qz);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetStdXM,
                                              value.std_x_m);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetStdYM,
                                              value.std_y_m);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetStdYawRad,
                                              value.std_yaw_rad);
    vision::wpilib2027::detail::WriteLeDouble(p + Obs::kOffsetAmbiguity,
                                              value.ambiguity);
    vision::wpilib2027::detail::WriteLeI32(p + Obs::kOffsetTagCount,
                                           value.tag_count);
    for (size_t i = 0; i < Obs::kMaxTags; ++i) {
      vision::wpilib2027::detail::WriteLeI32(
          p + Obs::kOffsetTagIds + i * sizeof(int32_t), value.tag_ids[i]);
    }
    p[Obs::kOffsetValid] = value.valid ? 1u : 0u;
    p[Obs::kOffsetSource] = static_cast<uint8_t>(value.source);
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
    config_.expected_layout_hash =
        detail::ToLowerAscii(config_.expected_layout_hash);

    wpi::nt::PubSubOptions obs_opts;
    obs_opts.pollStorage = kDefaultPollStorage;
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
    if (std::isfinite(detail::RotationRadians(field_heading))) {
      gyro_pub_.Set(field_heading);
      inst_.Flush();
    }

    // Always drain queue so stale poses never linger across gating toggles.
    const auto samples = fused_obs_sub_.ReadQueue();

    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return 0;
    }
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

    if (!IsHealthy(now_ns) || !IsLiveSource() || HasDisagreementAlert()) {
      return 0;
    }
    if (!config_.expected_layout_hash.empty() &&
        detail::ToLowerAscii(LayoutHash()) != config_.expected_layout_hash) {
      return 0;
    }

    const int64_t now_us = now_ns_i64 / kNsPerUs;
    size_t accepted = 0;

    for (const auto& sample : samples) {
      const VisionObservation& obs = sample.value;
      if (!obs.valid || obs.source != ObservationSource::kLive ||
          obs.capture_time_us <= 0 || obs.tag_count <= 0) {
        continue;
      }
      if (obs.capture_time_us <= last_capture_time_us_) continue;

      if (config_.max_observation_age_us < 0 ||
          config_.max_future_skew_us < 0) {
        continue;
      }
      // Overflow-safe age and future-skew comparisons.
      if (now_us > obs.capture_time_us &&
          (now_us - obs.capture_time_us) > config_.max_observation_age_us) {
        continue;
      }
      if (obs.capture_time_us > now_us &&
          (obs.capture_time_us - now_us) > config_.max_future_skew_us) {
        continue;
      }

      if (!std::isfinite(obs.pose_x_m) || !std::isfinite(obs.pose_y_m) ||
          !std::isfinite(obs.pose_z_m) || !std::isfinite(obs.pose_qw) ||
          !std::isfinite(obs.pose_qx) || !std::isfinite(obs.pose_qy) ||
          !std::isfinite(obs.pose_qz) || !std::isfinite(obs.std_x_m) ||
          !std::isfinite(obs.std_y_m) || !std::isfinite(obs.std_yaw_rad) ||
          !std::isfinite(obs.ambiguity) ||
          !std::isfinite(config_.max_pose_z_m) ||
          (config_.max_pose_z_m > 0.0 &&
           std::abs(obs.pose_z_m) > config_.max_pose_z_m) ||
          !std::isfinite(config_.max_single_tag_ambiguity) ||
          config_.max_single_tag_ambiguity < 0.0 || obs.ambiguity < 0.0 ||
          (obs.tag_count == 1 &&
           !(obs.ambiguity <= config_.max_single_tag_ambiguity)) ||
          !std::isfinite(config_.min_xy_std_m) ||
          !std::isfinite(config_.min_yaw_std_rad) ||
          config_.min_xy_std_m <= 0.0 || config_.min_yaw_std_rad <= 0.0 ||
          obs.std_x_m <= 0.0 || obs.std_y_m <= 0.0 || obs.std_yaw_rad <= 0.0 ||
          !(obs.std_x_m >= config_.min_xy_std_m) ||
          !(obs.std_y_m >= config_.min_xy_std_m) ||
          !(obs.std_yaw_rad >= config_.min_yaw_std_rad)) {
        continue;
      }

      const double qnorm_sq = obs.pose_qw * obs.pose_qw +
                              obs.pose_qx * obs.pose_qx +
                              obs.pose_qy * obs.pose_qy +
                              obs.pose_qz * obs.pose_qz;
      if (!std::isfinite(qnorm_sq) || qnorm_sq < kMinQuaternionNormSq) {
        continue;
      }

      last_capture_time_us_ = obs.capture_time_us;
      estimator.AddVisionMeasurement(
          obs.ToPose2d(), obs.CaptureTimeSec(),
          detail::StdDevArray3{obs.std_x_m, obs.std_y_m, obs.std_yaw_rad});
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
        wpi::units::nanosecond_t{
            static_cast<double>(detail::CurrentNtNowNs())});
  }

  bool IsHeartbeatAlive(wpi::units::nanosecond_t now_ns) const noexcept {
    int64_t now_ns_i64 = 0;
    if (!detail::TryNanosecondsToInt64(now_ns, &now_ns_i64)) {
      return false;
    }
    if (config_.heartbeat_timeout_ns <= 0 || last_heartbeat_value_ <= 0 ||
        last_heartbeat_advance_ns_ < 0 ||
        now_ns_i64 < last_heartbeat_advance_ns_) {
      return false;
    }
    const int64_t elapsed_ns = now_ns_i64 - last_heartbeat_advance_ns_;
    return elapsed_ns <= config_.heartbeat_timeout_ns;
  }

  // Raw retained `<prefix>/healthy` topic from the coprocessor.
  bool IsServerHealthy() const { return healthy_sub_.Get(); }

  // Fail-closed overall health: requires both a live heartbeat and healthy
  // coprocessor state so a retained `healthy=true` never masks a crash.
  bool IsHealthy(wpi::units::nanosecond_t now_ns) const {
    return IsHeartbeatAlive(now_ns) && IsServerHealthy();
  }

  bool IsHealthy() const {
    return IsHealthy(wpi::units::nanosecond_t{
        static_cast<double>(detail::CurrentNtNowNs())});
  }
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
