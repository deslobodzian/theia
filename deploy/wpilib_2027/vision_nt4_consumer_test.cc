// Unit test for VisionNt4Consumer.hpp compiled with -std=c++23 against a
// lightweight WPILib 2027 (SystemCore) wpi:: namespace shim.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "deploy/wpilib_2027/wpilib_2027_shim.hpp"
#include "deploy/wpilib_2027/VisionNt4Consumer.hpp"

namespace {

using vision::wpilib2027::VisionNt4Consumer;
using vision::wpilib2027::VisionNt4ConsumerConfig;
using vision::wpilib2027::VisionObservation;

// Compile-time wire-layout parity check between the standalone WPILib 2027
// consumer header and adapters/networktables/nt4_wire.hpp.
static_assert(VisionObservation::kMaxTags ==
              vision::nt4::kVisionObservationMaxTags);
static_assert(VisionObservation::kOffsetCaptureTimeUs ==
              vision::nt4::kVisionObservationCaptureTimeOffset);
static_assert(VisionObservation::kOffsetPoseXM ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dXOffset);
static_assert(VisionObservation::kOffsetPoseYM ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dYOffset);
static_assert(VisionObservation::kOffsetPoseZM ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dZOffset);
static_assert(VisionObservation::kOffsetPoseQw ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dQwOffset);
static_assert(VisionObservation::kOffsetPoseQx ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dQxOffset);
static_assert(VisionObservation::kOffsetPoseQy ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dQyOffset);
static_assert(VisionObservation::kOffsetPoseQz ==
              vision::nt4::kVisionObservationPoseOffset +
                  vision::nt4::kWpilibPose3dQzOffset);
static_assert(VisionObservation::kOffsetStdXM ==
              vision::nt4::kVisionObservationStdXOffset);
static_assert(VisionObservation::kOffsetStdYM ==
              vision::nt4::kVisionObservationStdYOffset);
static_assert(VisionObservation::kOffsetStdYawRad ==
              vision::nt4::kVisionObservationStdYawOffset);
static_assert(VisionObservation::kOffsetAmbiguity ==
              vision::nt4::kVisionObservationAmbiguityOffset);
static_assert(VisionObservation::kOffsetTagCount ==
              vision::nt4::kVisionObservationTagCountOffset);
static_assert(VisionObservation::kOffsetTagIds ==
              vision::nt4::kVisionObservationTagIdsOffset);
static_assert(VisionObservation::kOffsetValid ==
              vision::nt4::kVisionObservationValidOffset);
static_assert(VisionObservation::kOffsetSource ==
              vision::nt4::kVisionObservationSourceOffset);
static_assert(VisionObservation::kWireBytes ==
              vision::nt4::kVisionObservationWireBytes);

std::vector<uint8_t> PackWireViaServerCodec(const VisionObservation& obs) {
  vision::nt4::VisionObservationWire wire;
  wire.capture_time_us = obs.capture_time_us;
  wire.pose_x_m = obs.pose_x_m;
  wire.pose_y_m = obs.pose_y_m;
  wire.pose_z_m = obs.pose_z_m;
  wire.pose_qw = obs.pose_qw;
  wire.pose_qx = obs.pose_qx;
  wire.pose_qy = obs.pose_qy;
  wire.pose_qz = obs.pose_qz;
  wire.std_x_m = obs.std_x_m;
  wire.std_y_m = obs.std_y_m;
  wire.std_yaw_rad = obs.std_yaw_rad;
  wire.ambiguity = obs.ambiguity;
  wire.tag_count = obs.tag_count;
  wire.tag_ids = obs.tag_ids;
  wire.valid = obs.valid;
  wire.source =
      static_cast<vision::nt4::ObservationSource>(static_cast<uint8_t>(obs.source));
  return vision::nt4::EncodeWpilibVisionObservationStruct(wire);
}

TEST(VisionNt4ConsumerTest, StructPackUnpackMatches134ByteWireLayoutAndUnits) {
  using S = wpi::util::Struct<VisionObservation>;
  EXPECT_EQ(S::GetTypeName(), "VisionObservation");
  EXPECT_EQ(S::GetSize(), 134u);
  EXPECT_EQ(S::GetSchema(), vision::nt4::kVisionObservationStructSchema);

  VisionObservation obs;
  obs.capture_time_us = 12'345'678LL;
  obs.pose_x_m = 3.25;
  obs.pose_y_m = 4.50;
  obs.pose_z_m = 0.08;
  obs.pose_qw = std::cos(0.25);
  obs.pose_qx = 0.0;
  obs.pose_qy = 0.0;
  obs.pose_qz = std::sin(0.25);
  obs.std_x_m = 0.03;
  obs.std_y_m = 0.04;
  obs.std_yaw_rad = 0.02;
  obs.ambiguity = 0.09;
  obs.tag_count = 2;
  obs.tag_ids = {5, 11, 0, 0, 0, 0, 0, 0};
  obs.valid = true;
  obs.source = vision::wpilib2027::ObservationSource::kReplay;

  std::array<uint8_t, 134> packed{};
  S::Pack(packed, obs);
  const auto server_wire = PackWireViaServerCodec(obs);
  ASSERT_EQ(server_wire.size(), 134u);
  EXPECT_TRUE(std::equal(packed.begin(), packed.end(), server_wire.begin()));

  const auto unpacked = S::Unpack(server_wire);
  EXPECT_EQ(unpacked.capture_time_us, obs.capture_time_us);
  EXPECT_EQ(unpacked.CaptureTimeNsInt64(), 12'345'678LL * 1'000LL);
  EXPECT_DOUBLE_EQ(unpacked.CaptureTimeNs().value(), 12'345'678'000.0);
  EXPECT_NEAR(unpacked.CaptureTimeSec().value(), 12.345678, 1e-12);
  EXPECT_DOUBLE_EQ(unpacked.pose_x_m, obs.pose_x_m);
  EXPECT_DOUBLE_EQ(unpacked.pose_y_m, obs.pose_y_m);
  EXPECT_DOUBLE_EQ(unpacked.pose_z_m, obs.pose_z_m);
  EXPECT_DOUBLE_EQ(unpacked.pose_qw, obs.pose_qw);
  EXPECT_DOUBLE_EQ(unpacked.pose_qz, obs.pose_qz);
  EXPECT_DOUBLE_EQ(unpacked.std_x_m, obs.std_x_m);
  EXPECT_DOUBLE_EQ(unpacked.std_y_m, obs.std_y_m);
  EXPECT_DOUBLE_EQ(unpacked.std_yaw_rad, obs.std_yaw_rad);
  EXPECT_DOUBLE_EQ(unpacked.ambiguity, obs.ambiguity);
  EXPECT_EQ(unpacked.tag_count, 2);
  EXPECT_EQ(unpacked.tag_ids[0], 5);
  EXPECT_EQ(unpacked.tag_ids[1], 11);
  EXPECT_TRUE(unpacked.valid);
  EXPECT_EQ(unpacked.source, vision::wpilib2027::ObservationSource::kReplay);
  EXPECT_NEAR(unpacked.ToPose2d().Rotation().Radians(), 0.5, 1e-9);

  // Non-unit quaternions must normalize cleanly (matching RotationFromQuaternion / WPILib).
  VisionObservation non_unit = unpacked;
  non_unit.pose_qw *= 2.5;
  non_unit.pose_qx *= 2.5;
  non_unit.pose_qy *= 2.5;
  non_unit.pose_qz *= 2.5;
  EXPECT_NEAR(non_unit.ToPose2d().Rotation().Radians(), 0.5, 1e-9);
}

TEST(VisionNt4ConsumerTest, HeartbeatDisagreementAgeAndKeepDuplicatesGating) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  VisionNt4ConsumerConfig cfg;
  cfg.table_prefix = "/vision";
  cfg.expected_layout_hash = "0123456789abcdef";
  VisionNt4Consumer consumer(inst, cfg);

  // Verify keepDuplicates = true on gyro publisher & pollStorage = 8 on obs sub
  EXPECT_TRUE(st->pub_options["/vision/gyro_rotation2d"].keepDuplicates);
  EXPECT_EQ(st->sub_options["/vision/fused/observation"].pollStorage, 8u);

  wpi::math::SwerveDrivePoseEstimator<4> estimator;
  st->bools["/vision/healthy"] = true;
  st->bools["/vision/fused/disagreement_alert"] = false;
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";
  st->strings["/vision/field_layout_version"] = "2026.1";
  st->ints["/vision/heartbeat"] = 1;

  auto push_obs = [&](int64_t ts_us, double x_m, bool valid) {
    VisionObservation o;
    o.capture_time_us = ts_us;
    o.pose_x_m = x_m;
    o.pose_y_m = 2.0;
    o.std_x_m = 0.03;
    o.std_y_m = 0.04;
    o.std_yaw_rad = 0.02;
    o.tag_count = 2;
    o.valid = valid;
    st->raw_queues["/vision/fused/observation"].push_back(
        wpi::nt::TimestampedObject<std::vector<uint8_t>>{
            ts_us, PackWireViaServerCodec(o)});
  };

  // 1. Live heartbeat + healthy + valid observation -> accepted + Flush()
  const int64_t t0_us = 10'000'000LL;
  push_obs(t0_us - 20'000LL, 4.1, true);
  EXPECT_EQ(
      consumer.Periodic(
          estimator, wpi::math::Rotation2d{0.25},
          wpi::units::nanosecond_t{static_cast<double>(t0_us * 1'000LL)}),
      1u);
  EXPECT_EQ(st->flush_count, 1);
  EXPECT_EQ(st->published_rotations.size(), 1u);
  ASSERT_EQ(estimator.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(estimator.measurements[0].pose.X(), 4.1);
  EXPECT_NEAR(estimator.measurements[0].timestamp.value(),
              (t0_us - 20'000LL) * 1e-6, 1e-9);

  // 2. Same steady heading still publishes & flushes (keepDuplicates=true),
  //    but disagreement_alert=true drains and rejects observations.
  st->bools["/vision/fused/disagreement_alert"] = true;
  push_obs(t0_us + 20'000LL, 9.9, true);
  EXPECT_EQ(
      consumer.Periodic(
          estimator, wpi::math::Rotation2d{0.25},
          wpi::units::nanosecond_t{static_cast<double>((t0_us + 30'000LL) * 1'000LL)}),
      0u);
  EXPECT_EQ(st->flush_count, 2);
  EXPECT_EQ(st->published_rotations.size(), 2u);
  EXPECT_TRUE(st->raw_queues["/vision/fused/observation"].empty());
  EXPECT_EQ(estimator.measurements.size(), 1u);

  // 3. Recover disagreement, but stall heartbeat > 250 ms -> gated off!
  st->bools["/vision/fused/disagreement_alert"] = false;
  const int64_t t_stale_us = t0_us + 300'000LL;  // 300 ms since heartbeat=1
  push_obs(t_stale_us - 10'000LL, 5.5, true);
  EXPECT_EQ(
      consumer.Periodic(
          estimator, wpi::math::Rotation2d{0.25},
          wpi::units::nanosecond_t{static_cast<double>(t_stale_us * 1'000LL)}),
      0u);
  EXPECT_FALSE(consumer.IsHeartbeatAlive(
      wpi::units::nanosecond_t{static_cast<double>(t_stale_us * 1'000LL)}));
  EXPECT_EQ(estimator.measurements.size(), 1u);

  // 4. Heartbeat advances, but observation capture_time_us > 500 ms old -> rejected
  st->ints["/vision/heartbeat"] = 2;
  const int64_t t_old_base_us = t_stale_us + 20'000LL;
  push_obs(t_old_base_us - 600'000LL, 6.6, true);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.35},
                        wpi::units::nanosecond_t{
                            static_cast<double>(t_old_base_us * 1'000LL)}),
      0u);
  EXPECT_TRUE(consumer.IsHeartbeatAlive(wpi::units::nanosecond_t{
      static_cast<double>(t_old_base_us * 1'000LL)}));
  EXPECT_EQ(estimator.measurements.size(), 1u);

  // 5. Fresh valid observation after heartbeat recovery -> accepted!
  push_obs(t_old_base_us - 15'000LL, 6.8, true);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.35},
                        wpi::units::nanosecond_t{
                            static_cast<double>(t_old_base_us * 1'000LL)}),
      1u);
  EXPECT_EQ(estimator.measurements.size(), 2u);
  EXPECT_DOUBLE_EQ(estimator.measurements[1].pose.X(), 6.8);
}

TEST(VisionNt4ConsumerTest, RefusesDemoAndReplayObservations) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  VisionNt4Consumer consumer(inst);
  wpi::math::SwerveDrivePoseEstimator<4> estimator;

  st->bools["/vision/healthy"] = true;
  st->bools["/vision/fused/disagreement_alert"] = false;
  st->bools["/vision/demo"] = false;
  st->bools["/vision/replay"] = false;
  st->strings["/vision/source"] = "live";
  st->ints["/vision/heartbeat"] = 1;

  auto push_obs = [&](int64_t ts_us, double x_m,
                      vision::wpilib2027::ObservationSource src) {
    VisionObservation o;
    o.capture_time_us = ts_us;
    o.pose_x_m = x_m;
    o.pose_y_m = 2.0;
    o.std_x_m = 0.03;
    o.std_y_m = 0.04;
    o.std_yaw_rad = 0.02;
    o.tag_count = 2;
    o.valid = true;
    o.source = src;
    st->raw_queues["/vision/fused/observation"].push_back(
        wpi::nt::TimestampedObject<std::vector<uint8_t>>{
            ts_us, PackWireViaServerCodec(o)});
  };

  int64_t t_us = 20'000'000LL;
  // 1. Wire source = kDemo refused even when /vision/demo is false.
  push_obs(t_us - 10'000LL, 3.0, vision::wpilib2027::ObservationSource::kDemo);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      0u);
  EXPECT_TRUE(estimator.measurements.empty());

  // 2. Wire source = kReplay refused even when /vision/replay is false.
  t_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 2;
  push_obs(t_us - 10'000LL, 3.1, vision::wpilib2027::ObservationSource::kReplay);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      0u);
  EXPECT_TRUE(estimator.measurements.empty());

  // 3. Topic /vision/demo=true refuses even an observation claiming kLive.
  t_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 3;
  st->bools["/vision/demo"] = true;
  push_obs(t_us - 10'000LL, 3.2, vision::wpilib2027::ObservationSource::kLive);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      0u);
  EXPECT_TRUE(estimator.measurements.empty());

  // 4. Topic /vision/replay=true refuses even an observation claiming kLive.
  t_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 4;
  st->bools["/vision/demo"] = false;
  st->bools["/vision/replay"] = true;
  push_obs(t_us - 10'000LL, 3.3, vision::wpilib2027::ObservationSource::kLive);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      0u);
  EXPECT_TRUE(estimator.measurements.empty());

  // 5. Topic /vision/source="replay" refuses even when bools are false.
  t_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 5;
  st->bools["/vision/replay"] = false;
  st->strings["/vision/source"] = "replay";
  push_obs(t_us - 10'000LL, 3.4, vision::wpilib2027::ObservationSource::kLive);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      0u);
  EXPECT_TRUE(estimator.measurements.empty());

  // 6. Live source + clean topics -> accepted.
  t_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 6;
  st->strings["/vision/source"] = "live";
  push_obs(t_us - 10'000LL, 3.5, vision::wpilib2027::ObservationSource::kLive);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      1u);
  ASSERT_EQ(estimator.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(estimator.measurements[0].pose.X(), 3.5);
}

TEST(VisionNt4ConsumerTest, RecoversImmediatelyAfterMidMatchServerRestart) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  VisionNt4Consumer consumer(inst);
  wpi::math::SwerveDrivePoseEstimator<4> estimator;

  st->bools["/vision/healthy"] = true;
  st->bools["/vision/fused/disagreement_alert"] = false;
  st->bools["/vision/demo"] = false;
  st->bools["/vision/replay"] = false;
  st->strings["/vision/source"] = "live";

  auto push_obs = [&](int64_t ts_us, double x_m) {
    VisionObservation o;
    o.capture_time_us = ts_us;
    o.pose_x_m = x_m;
    o.pose_y_m = 1.5;
    o.std_x_m = 0.03;
    o.std_y_m = 0.04;
    o.std_yaw_rad = 0.02;
    o.tag_count = 2;
    o.valid = true;
    o.source = vision::wpilib2027::ObservationSource::kLive;
    st->raw_queues["/vision/fused/observation"].push_back(
        wpi::nt::TimestampedObject<std::vector<uint8_t>>{
            ts_us, PackWireViaServerCodec(o)});
  };

  // Before crash: server heartbeat reached 328.
  int64_t t_us = 30'000'000LL;
  st->ints["/vision/heartbeat"] = 328;
  push_obs(t_us - 10'000LL, 4.0);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      1u);
  ASSERT_EQ(estimator.measurements.size(), 1u);

  // Server crashes for 600 ms -> heartbeat stalls and times out (>250 ms).
  t_us += 600'000LL;
  push_obs(t_us - 10'000LL, 4.1);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      0u);
  EXPECT_FALSE(consumer.IsHeartbeatAlive(
      wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}));

  // Server restarts: heartbeat resets to 1 (much lower than 328!).
  // Consumer must recover immediately within its staleness window.
  t_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 1;
  push_obs(t_us - 10'000LL, 4.2);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      1u);
  EXPECT_TRUE(consumer.IsHeartbeatAlive(
      wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}));
  EXPECT_EQ(consumer.LatestHeartbeat(), 1);
  ASSERT_EQ(estimator.measurements.size(), 2u);
  EXPECT_DOUBLE_EQ(estimator.measurements[1].pose.X(), 4.2);

  // Subsequent restarted tick (heartbeat = 2) continues accepting.
  t_us += 30'000LL;
  st->ints["/vision/heartbeat"] = 2;
  push_obs(t_us - 10'000LL, 4.3);
  EXPECT_EQ(
      consumer.Periodic(estimator, wpi::math::Rotation2d{0.0},
                        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)}),
      1u);
  ASSERT_EQ(estimator.measurements.size(), 3u);
  EXPECT_DOUBLE_EQ(estimator.measurements[2].pose.X(), 4.3);
}

TEST(VisionNt4ConsumerTest, RejectsMalformedLayoutMismatchAndDegenerateObservations) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  VisionNt4ConsumerConfig cfg;
  cfg.expected_layout_hash = "0123456789abcdef";
  VisionNt4Consumer consumer(inst, cfg);
  wpi::math::SwerveDrivePoseEstimator<4> estimator;

  st->bools["/vision/healthy"] = true;
  st->bools["/vision/fused/disagreement_alert"] = false;
  st->bools["/vision/demo"] = false;
  st->bools["/vision/replay"] = false;
  st->strings["/vision/source"] = "live";
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";

  auto make_valid = [](int64_t ts_us, double x_m) {
    VisionObservation o;
    o.capture_time_us = ts_us;
    o.pose_x_m = x_m;
    o.pose_y_m = 2.0;
    o.pose_qw = 1.0;
    o.std_x_m = 0.03;
    o.std_y_m = 0.04;
    o.std_yaw_rad = 0.02;
    o.tag_count = 2;
    o.valid = true;
    o.source = vision::wpilib2027::ObservationSource::kLive;
    return o;
  };
  auto push = [&](const VisionObservation& o) {
    st->raw_queues["/vision/fused/observation"].push_back(
        wpi::nt::TimestampedObject<std::vector<uint8_t>>{
            o.capture_time_us, PackWireViaServerCodec(o)});
  };

  int64_t t_us = 40'000'000LL;
  int64_t hb = 1;
  auto step = [&]() -> size_t {
    st->ints["/vision/heartbeat"] = hb++;
    t_us += 20'000LL;
    return consumer.Periodic(
        estimator, wpi::math::Rotation2d{0.0},
        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)});
  };

  // Layout hash mismatch -> rejected.
  st->strings["/vision/field_layout_hash"] = "fedcba9876543210";
  push(make_valid(t_us + 10'000LL, 1.0));
  EXPECT_EQ(step(), 0u);
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";

  // tag_count == 0 -> rejected.
  {
    auto o = make_valid(t_us + 10'000LL, 1.1);
    o.tag_count = 0;
    push(o);
    EXPECT_EQ(step(), 0u);
  }
  // Zero quaternion -> rejected.
  {
    auto o = make_valid(t_us + 10'000LL, 1.2);
    o.pose_qw = 0.0;
    o.pose_qx = 0.0;
    o.pose_qy = 0.0;
    o.pose_qz = 0.0;
    push(o);
    EXPECT_EQ(step(), 0u);
  }
  // Below stddev floor -> rejected.
  {
    auto o = make_valid(t_us + 10'000LL, 1.3);
    o.std_x_m = 0.001;
    push(o);
    EXPECT_EQ(step(), 0u);
  }
  {
    auto o = make_valid(t_us + 10'000LL, 1.35);
    o.std_yaw_rad = 0.0005;
    push(o);
    EXPECT_EQ(step(), 0u);
  }
  // NaN coordinate -> rejected.
  {
    auto o = make_valid(t_us + 10'000LL, std::numeric_limits<double>::quiet_NaN());
    push(o);
    EXPECT_EQ(step(), 0u);
  }
  // Future timestamp skew > max_future_skew_us (50 ms) -> rejected.
  {
    auto o = make_valid(t_us + 200'000LL, 1.4);
    push(o);
    EXPECT_EQ(step(), 0u);
  }
  EXPECT_TRUE(estimator.measurements.empty());

  // Valid observation accepted; duplicate timestamp immediately after rejected.
  const int64_t dup_ts = t_us + 10'000LL;
  push(make_valid(dup_ts, 1.5));
  push(make_valid(dup_ts, 1.6));
  EXPECT_EQ(step(), 1u);
  ASSERT_EQ(estimator.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(estimator.measurements[0].pose.X(), 1.5);
}

TEST(VisionNt4ConsumerTest, SingleTagAmbiguityAndInvalidAmbiguityGating) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  VisionNt4Consumer consumer(inst);
  wpi::math::SwerveDrivePoseEstimator<4> estimator;

  st->bools["/vision/healthy"] = true;
  st->bools["/vision/fused/disagreement_alert"] = false;
  st->bools["/vision/demo"] = false;
  st->bools["/vision/replay"] = false;
  st->strings["/vision/source"] = "live";

  auto make_obs = [](int64_t ts_us, double x_m, int32_t tag_count,
                     double ambiguity) {
    VisionObservation o;
    o.capture_time_us = ts_us;
    o.pose_x_m = x_m;
    o.pose_y_m = 2.0;
    o.pose_qw = 1.0;
    o.std_x_m = 0.03;
    o.std_y_m = 0.04;
    o.std_yaw_rad = 0.02;
    o.ambiguity = ambiguity;
    o.tag_count = tag_count;
    o.valid = true;
    o.source = vision::wpilib2027::ObservationSource::kLive;
    return o;
  };
  auto push = [&](const VisionObservation& o) {
    st->raw_queues["/vision/fused/observation"].push_back(
        wpi::nt::TimestampedObject<std::vector<uint8_t>>{
            o.capture_time_us, PackWireViaServerCodec(o)});
  };

  int64_t t_us = 50'000'000LL;
  int64_t hb = 1;
  auto step = [&]() -> size_t {
    st->ints["/vision/heartbeat"] = hb++;
    t_us += 20'000LL;
    return consumer.Periodic(
        estimator, wpi::math::Rotation2d{0.0},
        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)});
  };

  // Single-tag high ambiguity (> 0.25 default) -> rejected.
  push(make_obs(t_us + 10'000LL, 2.0, /*tag_count=*/1, 0.26));
  EXPECT_EQ(step(), 0u);

  // Non-finite and negative ambiguity -> always rejected (single & multi-tag).
  for (int32_t tags : {1, 2}) {
    push(make_obs(t_us + 10'000LL, 2.1, tags,
                  std::numeric_limits<double>::quiet_NaN()));
    EXPECT_EQ(step(), 0u);
    push(make_obs(t_us + 10'000LL, 2.2, tags,
                  std::numeric_limits<double>::infinity()));
    EXPECT_EQ(step(), 0u);
    push(make_obs(t_us + 10'000LL, 2.3, tags,
                  -std::numeric_limits<double>::infinity()));
    EXPECT_EQ(step(), 0u);
    push(make_obs(t_us + 10'000LL, 2.4, tags, -0.01));
    EXPECT_EQ(step(), 0u);
  }
  EXPECT_TRUE(estimator.measurements.empty());

  // Single-tag low ambiguity (<= 0.25) -> accepted.
  push(make_obs(t_us + 10'000LL, 2.5, /*tag_count=*/1, 0.12));
  EXPECT_EQ(step(), 1u);
  push(make_obs(t_us + 10'000LL, 2.6, /*tag_count=*/1, 0.25));
  EXPECT_EQ(step(), 1u);

  // Multi-tag with ambiguity > 0.25 (still finite & >= 0) -> accepted.
  push(make_obs(t_us + 10'000LL, 2.7, /*tag_count=*/2, 0.35));
  EXPECT_EQ(step(), 1u);

  ASSERT_EQ(estimator.measurements.size(), 3u);
  EXPECT_DOUBLE_EQ(estimator.measurements[0].pose.X(), 2.5);
  EXPECT_DOUBLE_EQ(estimator.measurements[1].pose.X(), 2.6);
  EXPECT_DOUBLE_EQ(estimator.measurements[2].pose.X(), 2.7);

  // Custom max_single_tag_ambiguity config overrides the 0.25 default cleanly.
  VisionNt4ConsumerConfig strict_cfg;
  strict_cfg.max_single_tag_ambiguity = 0.15;
  VisionNt4Consumer strict_consumer(inst, strict_cfg);
  wpi::math::SwerveDrivePoseEstimator<4> strict_estimator;
  auto strict_step = [&]() -> size_t {
    st->ints["/vision/heartbeat"] = hb++;
    t_us += 20'000LL;
    return strict_consumer.Periodic(
        strict_estimator, wpi::math::Rotation2d{0.0},
        wpi::units::nanosecond_t{static_cast<double>(t_us * 1'000LL)});
  };
  push(make_obs(t_us + 10'000LL, 3.0, /*tag_count=*/1, 0.18));
  EXPECT_EQ(strict_step(), 0u);
  push(make_obs(t_us + 10'000LL, 3.1, /*tag_count=*/1, 0.14));
  EXPECT_EQ(strict_step(), 1u);
  ASSERT_EQ(strict_estimator.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(strict_estimator.measurements[0].pose.X(), 3.1);
}

TEST(VisionNt4ConsumerTest, SafetyParityHeartbeatHealthGyroFinitenessOverflowZAndTagZero) {
  // 1. NormalizePrefix("///") falls back to "/vision".
  EXPECT_EQ(vision::wpilib2027::detail::NormalizePrefix(""), "/vision");
  EXPECT_EQ(vision::wpilib2027::detail::NormalizePrefix("/"), "/vision");
  EXPECT_EQ(vision::wpilib2027::detail::NormalizePrefix("///"), "/vision");
  EXPECT_EQ(vision::wpilib2027::detail::NormalizePrefix("//custom///"),
            "/custom");

  // 2. ActiveTagIds preserves Tag 0 and ignores -1 trailing padding.
  {
    VisionObservation obs;
    obs.tag_count = 2;
    obs.tag_ids[0] = 0;
    obs.tag_ids[1] = 7;
    EXPECT_EQ(obs.ActiveTagIds(), (std::vector<int32_t>{0, 7}));
  }

  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  VisionNt4ConsumerConfig cfg;
  cfg.table_prefix = "///";
  VisionNt4Consumer consumer(inst, cfg);
  wpi::math::SwerveDrivePoseEstimator<4> estimator;

  st->bools["/vision/healthy"] = true;
  st->strings["/vision/source"] = "live";
  st->ints["/vision/heartbeat"] = 1;

  // 3. Retained healthy=true MUST NOT report IsHealthy() before heartbeat is alive.
  const int64_t t0_us = 60'000'000LL;
  const auto t0_ns =
      wpi::units::nanosecond_t{static_cast<double>(t0_us * 1'000LL)};
  EXPECT_TRUE(consumer.IsServerHealthy());
  EXPECT_FALSE(consumer.IsHealthy(t0_ns));

  // 4. Non-finite gyro heading MUST NOT be published or flushed, and NaN/huge
  //    now_ns MUST fail closed without UB.
  EXPECT_EQ(
      consumer.Periodic(
          estimator,
          wpi::math::Rotation2d{std::numeric_limits<double>::quiet_NaN()},
          wpi::units::nanosecond_t{std::numeric_limits<double>::quiet_NaN()}),
      0u);
  EXPECT_EQ(st->published_rotations.size(), 0u);
  EXPECT_EQ(st->flush_count, 0);
  EXPECT_FALSE(consumer.IsHeartbeatAlive(
      wpi::units::nanosecond_t{std::numeric_limits<double>::infinity()}));
  EXPECT_FALSE(consumer.IsHeartbeatAlive(wpi::units::nanosecond_t{1e30}));

  // 5. Valid heartbeat brings IsHealthy(now_ns) true; stalled heartbeat drops it
  //    false even when retained /vision/healthy remains true.
  auto make_obs = [](int64_t ts_us, double z_m) {
    VisionObservation o;
    o.capture_time_us = ts_us;
    o.pose_x_m = 2.0;
    o.pose_y_m = 3.0;
    o.pose_z_m = z_m;
    o.pose_qw = 1.0;
    o.std_x_m = 0.04;
    o.std_y_m = 0.04;
    o.std_yaw_rad = 0.02;
    o.tag_count = 1;
    o.tag_ids[0] = 0;  // Tag 0
    o.valid = true;
    o.source = vision::wpilib2027::ObservationSource::kLive;
    return o;
  };
  auto push = [&](const VisionObservation& o) {
    st->raw_queues["/vision/fused/observation"].push_back(
        wpi::nt::TimestampedObject<std::vector<uint8_t>>{
            o.capture_time_us, PackWireViaServerCodec(o)});
  };

  // Airborne pose_z_m > max_pose_z_m (0.75 m) is rejected.
  push(make_obs(t0_us - 10'000LL, 1.25));
  EXPECT_EQ(consumer.Periodic(estimator, wpi::math::Rotation2d{0.1}, t0_ns), 0u);
  EXPECT_TRUE(consumer.IsHealthy(t0_ns));
  EXPECT_EQ(st->published_rotations.size(), 1u);

  // Overflow-extreme capture_time_us (INT64_MAX) is rejected without signed overflow UB.
  push(make_obs(std::numeric_limits<int64_t>::max(), 0.05));
  EXPECT_EQ(consumer.Periodic(estimator, wpi::math::Rotation2d{0.1}, t0_ns), 0u);

  // Valid Tag 0 observation within Z bounds is accepted.
  push(make_obs(t0_us - 5'000LL, 0.20));
  EXPECT_EQ(consumer.Periodic(estimator, wpi::math::Rotation2d{0.1}, t0_ns), 1u);
  ASSERT_EQ(estimator.measurements.size(), 1u);

  // Stalled heartbeat > 250 ms causes IsHealthy(now_ns) to return false.
  const auto t_stale_ns = wpi::units::nanosecond_t{
      static_cast<double>((t0_us + 300'000LL) * 1'000LL)};
  EXPECT_FALSE(consumer.IsHealthy(t_stale_ns));

  // Negative timestamps fail closed without signed subtraction overflow.
  const auto t_neg_ns = wpi::units::nanosecond_t{-1'000'000'000.0};
  EXPECT_FALSE(consumer.IsHeartbeatAlive(t_neg_ns));
  push(make_obs(std::numeric_limits<int64_t>::max(), 0.05));
  EXPECT_EQ(consumer.Periodic(estimator, wpi::math::Rotation2d{0.1}, t_neg_ns),
            0u);

  // Case-insensitive expected_layout_hash matches lowercase NT4 topic value.
  VisionNt4ConsumerConfig upper_cfg;
  upper_cfg.expected_layout_hash = "0123456789ABCDEF";
  VisionNt4Consumer upper_consumer(inst, upper_cfg);
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";
  st->ints["/vision/heartbeat"] = 2;
  push(make_obs(t0_us - 4'000LL, 0.15));
  EXPECT_EQ(
      upper_consumer.Periodic(estimator, wpi::math::Rotation2d{0.1}, t0_ns),
      1u);
}

}  // namespace
