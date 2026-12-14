#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include "theia/WireCodec.hpp"

#if !defined(THEIA_WPILIB_SHIM)
#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/math/geometry/Quaternion.hpp>
#include <wpi/math/geometry/Rotation3d.hpp>
#include <wpi/math/geometry/Translation3d.hpp>
#include <wpi/units/length.hpp>
#include <wpi/units/time.hpp>
#include <wpi/util/array.hpp>
#include <wpi/util/struct/Struct.hpp>
#endif

namespace theia {

// Exact SI time-unit conversion factors.
inline constexpr int64_t kNsPerUs = 1'000LL;
inline constexpr int64_t kNsPerMs = 1'000'000LL;
inline constexpr int64_t kUsPerMs = 1'000LL;
inline constexpr double kSecondsPerUs = 1e-6;

// WPILib pose estimator vision standard deviation array arities:
// 2D PoseEstimator expects [x_m, y_m, yaw_rad];
// 3D PoseEstimator3d expects [x_m, y_m, z_m, angle_rad].
inline constexpr size_t kPose2dStdDevCount = 3;
inline constexpr size_t kPose3dStdDevCount = 4;

// Origin of a VisionObservation published over NetworkTables 4.
enum class ObservationSource : uint8_t {
  kLive = 0,
  kDemo = 1,
  kReplay = 2,
};

constexpr bool IsKnownObservationSource(ObservationSource source) noexcept {
  return source == ObservationSource::kLive ||
         source == ObservationSource::kDemo ||
         source == ObservationSource::kReplay;
}

constexpr std::string_view ObservationSourceToString(
    ObservationSource source) noexcept {
  switch (source) {
    case ObservationSource::kLive:
      return "live";
    case ObservationSource::kDemo:
      return "demo";
    case ObservationSource::kReplay:
      return "replay";
    default:
      return "unknown";
  }
}

// Atomic 134-byte packed WPILib NT4 struct matching Theia's
// `struct:VisionObservation` schema. All poses are field-relative in WPILib
// 2027 NWU field-center coordinates (origin at field center, +X toward Blue
// alliance wall, +Y left when facing +X, +Z up) and timestamps are in robot
// NT4 server clock microseconds (synchronized via 5-sample median RTT).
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

  // Converts NT4 wire microsecond capture timestamp to integer nanoseconds
  // with saturation guard against signed 64-bit overflow.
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

  // Capture timestamp in seconds, matching WPILib 2027 PoseEstimator's
  // MathSharedStore::GetTimestamp() / wpi::util::Now() monotonic clock epoch.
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

  wpi::math::Pose2d ToPose2d() const noexcept { return ToPose3d().ToPose2d(); }

  // Returns 2D pose estimator standard deviations [x_m, y_m, yaw_rad].
  wpi::util::array<double, kPose2dStdDevCount> StdDevs() const noexcept {
    return wpi::util::array<double, kPose2dStdDevCount>{std_x_m, std_y_m,
                                                        std_yaw_rad};
  }

  // Returns conservative 3D pose estimator standard deviations
  // [x_m, y_m, max(min_z_std_m, z_std_scale * max(x_m, y_m)), yaw_rad].
  wpi::util::array<double, kPose3dStdDevCount> StdDevs3d(
      double z_std_scale = 1.0, double min_z_std_m = 0.0) const noexcept {
    const double scaled_z = z_std_scale * std::max(std_x_m, std_y_m);
    const double z_std = std::max(min_z_std_m, scaled_z);
    return wpi::util::array<double, kPose3dStdDevCount>{std_x_m, std_y_m, z_std,
                                                        std_yaw_rad};
  }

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

  constexpr bool IsMultiTag() const noexcept { return tag_count >= 2; }
};

// Compile-time verification of the exact 134-byte packed wire layout.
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

}  // namespace theia

template <>
struct wpi::util::Struct<theia::VisionObservation> {
  static constexpr std::string_view GetTypeName() {
    return "VisionObservation";
  }

  static constexpr size_t GetSize() {
    return theia::VisionObservation::kWireBytes;
  }

  static constexpr std::string_view GetSchema() {
    return theia::VisionObservation::kStructSchema;
  }

  static theia::VisionObservation Unpack(std::span<const uint8_t> data) {
    using Obs = theia::VisionObservation;
    Obs obs;
    if (data.size() < Obs::kWireBytes) {
      return obs;
    }
    const uint8_t* p = data.data();
    obs.capture_time_us = theia::ReadLeI64(p + Obs::kOffsetCaptureTimeUs);
    obs.pose_x_m = theia::ReadLeDouble(p + Obs::kOffsetPoseXM);
    obs.pose_y_m = theia::ReadLeDouble(p + Obs::kOffsetPoseYM);
    obs.pose_z_m = theia::ReadLeDouble(p + Obs::kOffsetPoseZM);
    obs.pose_qw = theia::ReadLeDouble(p + Obs::kOffsetPoseQw);
    obs.pose_qx = theia::ReadLeDouble(p + Obs::kOffsetPoseQx);
    obs.pose_qy = theia::ReadLeDouble(p + Obs::kOffsetPoseQy);
    obs.pose_qz = theia::ReadLeDouble(p + Obs::kOffsetPoseQz);
    obs.std_x_m = theia::ReadLeDouble(p + Obs::kOffsetStdXM);
    obs.std_y_m = theia::ReadLeDouble(p + Obs::kOffsetStdYM);
    obs.std_yaw_rad = theia::ReadLeDouble(p + Obs::kOffsetStdYawRad);
    obs.ambiguity = theia::ReadLeDouble(p + Obs::kOffsetAmbiguity);
    obs.tag_count = theia::ReadLeI32(p + Obs::kOffsetTagCount);
    for (size_t i = 0; i < Obs::kMaxTags; ++i) {
      obs.tag_ids[i] =
          theia::ReadLeI32(p + Obs::kOffsetTagIds + i * sizeof(int32_t));
    }
    obs.valid = (p[Obs::kOffsetValid] != 0);
    obs.source = static_cast<theia::ObservationSource>(p[Obs::kOffsetSource]);
    return obs;
  }

  static void Pack(std::span<uint8_t> data,
                   const theia::VisionObservation& value) {
    using Obs = theia::VisionObservation;
    if (data.size() < Obs::kWireBytes) {
      return;
    }
    uint8_t* p = data.data();
    theia::WriteLeI64(p + Obs::kOffsetCaptureTimeUs, value.capture_time_us);
    theia::WriteLeDouble(p + Obs::kOffsetPoseXM, value.pose_x_m);
    theia::WriteLeDouble(p + Obs::kOffsetPoseYM, value.pose_y_m);
    theia::WriteLeDouble(p + Obs::kOffsetPoseZM, value.pose_z_m);
    theia::WriteLeDouble(p + Obs::kOffsetPoseQw, value.pose_qw);
    theia::WriteLeDouble(p + Obs::kOffsetPoseQx, value.pose_qx);
    theia::WriteLeDouble(p + Obs::kOffsetPoseQy, value.pose_qy);
    theia::WriteLeDouble(p + Obs::kOffsetPoseQz, value.pose_qz);
    theia::WriteLeDouble(p + Obs::kOffsetStdXM, value.std_x_m);
    theia::WriteLeDouble(p + Obs::kOffsetStdYM, value.std_y_m);
    theia::WriteLeDouble(p + Obs::kOffsetStdYawRad, value.std_yaw_rad);
    theia::WriteLeDouble(p + Obs::kOffsetAmbiguity, value.ambiguity);
    theia::WriteLeI32(p + Obs::kOffsetTagCount, value.tag_count);
    for (size_t i = 0; i < Obs::kMaxTags; ++i) {
      theia::WriteLeI32(p + Obs::kOffsetTagIds + i * sizeof(int32_t),
                        value.tag_ids[i]);
    }
    p[Obs::kOffsetValid] = value.valid ? 1u : 0u;
    p[Obs::kOffsetSource] = static_cast<uint8_t>(value.source);
  }
};

#if !defined(THEIA_WPILIB_SHIM)
static_assert(wpi::util::StructSerializable<theia::VisionObservation>);
#endif
