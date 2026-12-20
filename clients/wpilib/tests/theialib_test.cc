// Hermetic unit & wire-parity tests for header-only C++23 TheiaLib.
// Verifies byte-exact wire compatibility with adapters/networktables/nt4_wire,
// SanitizeTopicSegment parity, per-camera TheiaCamera readers, fail-closed
// safety gates, diagnostic counters/reasons, sim pose publishing, move
// semantics, and C++23 UpdatePoseEstimator concepts across 2D/3D/custom
// pose estimators.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "clients/wpilib/tests/wpilib_2027_test_shim.hpp"
#include "theia/TheiaCamera.hpp"
#include "theia/TheiaVision.hpp"
#include "theia/Types.hpp"
#include "theia/Version.hpp"
#include "theia/VisionObservation.hpp"
#include "theia/WireCodec.hpp"

namespace {

using theia::CameraStatus;
using theia::Config;
using theia::ObservationSource;
using theia::PoseEstimate;
using theia::RejectionReason;
using theia::SystemStatus;
using theia::TheiaCamera;
using theia::TheiaVision;
using theia::VisionObservation;

// Compile-time wire-layout parity with adapters/networktables/nt4_wire.hpp.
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
static_assert(VisionObservation::kStructSchema ==
              vision::nt4::kVisionObservationStructSchema);

// Non-copyable, movable API contracts.
static_assert(!std::is_copy_constructible_v<TheiaVision>);
static_assert(!std::is_copy_assignable_v<TheiaVision>);
static_assert(std::is_move_constructible_v<TheiaVision>);
static_assert(std::is_move_assignable_v<TheiaVision>);
static_assert(!std::is_copy_constructible_v<TheiaCamera>);
static_assert(!std::is_copy_assignable_v<TheiaCamera>);
static_assert(std::is_move_constructible_v<TheiaCamera>);
static_assert(std::is_move_assignable_v<TheiaCamera>);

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
  wire.source = static_cast<vision::nt4::ObservationSource>(
      static_cast<uint8_t>(obs.source));
  return vision::nt4::EncodeWpilibVisionObservationStruct(wire);
}

VisionObservation MakeValidObs(int64_t capture_us, double x_m = 3.2,
                               double y_m = 4.1, double z_m = 0.05) {
  VisionObservation obs;
  obs.capture_time_us = capture_us;
  obs.pose_x_m = x_m;
  obs.pose_y_m = y_m;
  obs.pose_z_m = z_m;
  obs.pose_qw = 1.0;
  obs.std_x_m = 0.03;
  obs.std_y_m = 0.04;
  obs.std_yaw_rad = 0.02;
  obs.ambiguity = 0.08;
  obs.tag_count = 2;
  obs.tag_ids = {5, 11, 0, 0, 0, 0, 0, 0};
  obs.valid = true;
  obs.source = ObservationSource::kLive;
  return obs;
}

void SeedHealthyServer(const std::shared_ptr<wpi::nt::MockNtState>& st,
                       const std::string& prefix = "/vision",
                       int64_t heartbeat = 1) {
  st->bools[prefix + "/healthy"] = true;
  st->bools[prefix + "/demo"] = false;
  st->bools[prefix + "/replay"] = false;
  st->strings[prefix + "/source"] = "live";
  st->bools[prefix + "/fused/disagreement_alert"] = false;
  st->doubles[prefix + "/fused/disagreement_m"] = 0.02;
  st->doubles[prefix + "/fused/disagreement_deg"] = 0.4;
  st->string_arrays[prefix + "/fused/contributing_cameras"] = {"front_left",
                                                               "front_right"};
  st->strings[prefix + "/field_layout_name"] = "2026-rebuilt";
  st->strings[prefix + "/field_layout_version"] = "2026.1";
  st->strings[prefix + "/field_layout_hash"] = "0123456789abcdef";
  st->strings[prefix + "/layout_error"] = "";
  st->ints[prefix + "/heartbeat"] = heartbeat;
}

void PushFusedObs(const std::shared_ptr<wpi::nt::MockNtState>& st,
                  const VisionObservation& obs,
                  const std::string& prefix = "/vision") {
  auto bytes = PackWireViaServerCodec(obs);
  const int64_t ts_ns = obs.CaptureTimeNsInt64();
  st->raw_latest[prefix + "/fused/observation"] = bytes;
  st->raw_queues[prefix + "/fused/observation"].push_back(
      wpi::nt::Timestamped<std::vector<uint8_t>>{ts_ns, ts_ns,
                                                 std::move(bytes)});
}

wpi::units::nanosecond_t UsToNs(int64_t us) {
  return wpi::units::nanosecond_t{static_cast<double>(us * theia::kNsPerUs)};
}

TEST(TheiaLibTest, VersionAndWireCodecParity) {
  EXPECT_EQ(theia::kVersionMajor, 2027);
  EXPECT_EQ(theia::kVersionMinor, 1);
  EXPECT_EQ(theia::kVersionPatch, 0);
  EXPECT_EQ(theia::kVersionString, "2027.1.0");
  EXPECT_EQ(theia::kWireProtocolVersion, 1u);

  // Prefix normalization edge cases.
  EXPECT_EQ(theia::NormalizeTablePrefix(""), "/vision");
  EXPECT_EQ(theia::NormalizeTablePrefix("/"), "/vision");
  EXPECT_EQ(theia::NormalizeTablePrefix("///"), "/vision");
  EXPECT_EQ(theia::NormalizeTablePrefix("vision"), "/vision");
  EXPECT_EQ(theia::NormalizeTablePrefix("/vision/"), "/vision");
  EXPECT_EQ(theia::NormalizeTablePrefix("//team/vision///"), "/team/vision");

  // Exact SanitizeTopicSegment parity with adapters/networktables/nt4_wire.cc.
  const std::vector<std::string_view> cases = {
      "",
      "   ",
      "___",
      "Front Left",
      "  Front / Left!!  ",
      "cam__01___",
      "front-cam_1",
      "RearRight#2 (USB 3.0)",
      "/leading/slash/",
      "a b  c   d",
      "---",
      "_leading",
      "trailing_",
      "Cam@123$456%",
      "upper_LOWER-09",
  };
  for (std::string_view raw : cases) {
    EXPECT_EQ(theia::SanitizeTopicSegment(raw),
              vision::nt4::SanitizeNt4TopicSegment(raw))
        << "mismatch for input: " << raw;
  }
}

TEST(TheiaLibTest, VisionObservationPackUnpackAndHelpers) {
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
  obs.std_y_m = 0.05;
  obs.std_yaw_rad = 0.02;
  obs.ambiguity = 0.09;
  obs.tag_count = 3;
  obs.tag_ids = {5, 11, 16, 0, 0, 0, 0, 0};
  obs.valid = true;
  obs.source = ObservationSource::kReplay;

  std::array<uint8_t, VisionObservation::kWireBytes> packed{};
  S::Pack(packed, obs);
  const auto server_wire = PackWireViaServerCodec(obs);
  ASSERT_EQ(server_wire.size(), VisionObservation::kWireBytes);
  EXPECT_TRUE(std::equal(packed.begin(), packed.end(), server_wire.begin()));

  const VisionObservation unpacked = S::Unpack(server_wire);
  EXPECT_EQ(unpacked.capture_time_us, obs.capture_time_us);
  EXPECT_EQ(unpacked.CaptureTimeNsInt64(), 12'345'678LL * 1'000LL);
  EXPECT_DOUBLE_EQ(unpacked.CaptureTimeNs().value(), 12'345'678'000.0);
  EXPECT_NEAR(unpacked.CaptureTimeSec().value(), 12.345678, 1e-12);
  EXPECT_DOUBLE_EQ(unpacked.ToPose3d().X().value(), 3.25);
  EXPECT_DOUBLE_EQ(unpacked.ToPose3d().Y().value(), 4.50);
  EXPECT_DOUBLE_EQ(unpacked.ToPose3d().Z().value(), 0.08);
  EXPECT_NEAR(unpacked.ToPose2d().Rotation().Radians().value(), 0.5, 1e-9);
  EXPECT_TRUE(unpacked.IsMultiTag());

  const auto stds = unpacked.StdDevs();
  EXPECT_DOUBLE_EQ(stds[0], 0.03);
  EXPECT_DOUBLE_EQ(stds[1], 0.05);
  EXPECT_DOUBLE_EQ(stds[2], 0.02);

  const auto stds3d = unpacked.StdDevs3d();
  EXPECT_DOUBLE_EQ(stds3d[0], 0.03);
  EXPECT_DOUBLE_EQ(stds3d[1], 0.05);
  EXPECT_DOUBLE_EQ(stds3d[2], 0.05);
  EXPECT_DOUBLE_EQ(stds3d[3], 0.02);

  const auto active_ids = unpacked.ActiveTagIds();
  EXPECT_EQ(active_ids, (std::vector<int32_t>{5, 11, 16}));

  // Truncated buffer returns default invalid observation cleanly.
  std::array<uint8_t, 16> truncated{};
  EXPECT_FALSE(S::Unpack(truncated).valid);

  // Overflow-safe tag_count > kMaxTags clamps cleanly.
  VisionObservation many_tags = unpacked;
  many_tags.tag_count = 12;
  many_tags.tag_ids = {1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_EQ(many_tags.ActiveTagIds().size(), VisionObservation::kMaxTags);

  // Source string formatting.
  EXPECT_EQ(theia::ObservationSourceToString(ObservationSource::kLive), "live");
  EXPECT_EQ(theia::ObservationSourceToString(ObservationSource::kDemo), "demo");
  EXPECT_EQ(theia::ObservationSourceToString(ObservationSource::kReplay),
            "replay");
  EXPECT_EQ(
      theia::ObservationSourceToString(static_cast<ObservationSource>(99)),
      "unknown");
}

TEST(TheiaLibTest, TheiaCameraReadsExactPerCameraTopics) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{inst, Config{.table_prefix = "vision/", .poll_storage = 12}};
  TheiaCamera cam = vision.GetCamera("Front Left");

  EXPECT_EQ(cam.Name(), "Front Left");
  EXPECT_EQ(cam.TopicSlug(), "Front_Left");
  EXPECT_EQ(cam.TopicPrefix(), "/vision/Front_Left");
  EXPECT_EQ(st->sub_options["/vision/Front_Left/observation"].pollStorage, 12u);

  st->bools["/vision/Front_Left/healthy"] = true;
  st->bools["/vision/Front_Left/has_target"] = true;
  st->strings["/vision/Front_Left/pose_trust"] = "multi_tag";
  st->ints["/vision/Front_Left/tag_count"] = 3;
  st->doubles["/vision/Front_Left/fps"] = 59.8;
  st->doubles["/vision/Front_Left/latency_ms"] = 14.2;
  st->doubles["/vision/Front_Left/reproj_rms_px"] = 0.42;
  st->doubles["/vision/Front_Left/ambiguity"] = 0.04;
  st->ints["/vision/Front_Left/heartbeat"] = 42;

  const VisionObservation obs = MakeValidObs(5'000'000LL, 2.2, 3.3, 0.01);
  auto bytes = PackWireViaServerCodec(obs);
  st->raw_latest["/vision/Front_Left/observation"] = bytes;
  st->raw_queues["/vision/Front_Left/observation"].push_back(
      wpi::nt::Timestamped<std::vector<uint8_t>>{5'000'000'000LL,
                                                 5'000'000'000LL, bytes});

  const CameraStatus status = cam.GetStatus();
  EXPECT_EQ(status.camera_name, "Front Left");
  EXPECT_EQ(status.topic_slug, "Front_Left");
  EXPECT_TRUE(status.healthy);
  EXPECT_TRUE(status.has_target);
  EXPECT_EQ(status.pose_trust, "multi_tag");
  EXPECT_EQ(status.tag_count, 3);
  EXPECT_DOUBLE_EQ(status.fps, 59.8);
  EXPECT_DOUBLE_EQ(status.latency_ms, 14.2);
  EXPECT_DOUBLE_EQ(status.reproj_rms_px, 0.42);
  EXPECT_DOUBLE_EQ(status.ambiguity, 0.04);
  EXPECT_EQ(status.heartbeat, 42);

  const auto valid_obs = cam.LatestValidObservation();
  ASSERT_TRUE(valid_obs.has_value());
  EXPECT_DOUBLE_EQ(valid_obs->pose_x_m, 2.2);

  const auto queued = cam.ReadObservationQueue();
  ASSERT_EQ(queued.size(), 1u);
  EXPECT_DOUBLE_EQ(queued[0].pose_y_m, 3.3);
  EXPECT_TRUE(cam.ReadObservationQueue().empty());

  // NaN pose makes LatestValidObservation() fail closed to std::nullopt.
  VisionObservation bad_obs = obs;
  bad_obs.pose_x_m = std::numeric_limits<double>::quiet_NaN();
  st->raw_latest["/vision/Front_Left/observation"] =
      PackWireViaServerCodec(bad_obs);
  EXPECT_FALSE(cam.LatestValidObservation().has_value());

  // Non-finite / non-positive stddevs, negative/NaN ambiguity, and unknown
  // ObservationSource must also fail closed in LatestValidObservation().
  {
    auto bad_std_nan = obs;
    bad_std_nan.std_x_m = std::numeric_limits<double>::quiet_NaN();
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(bad_std_nan);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }
  {
    auto bad_std_zero = obs;
    bad_std_zero.std_y_m = 0.0;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(bad_std_zero);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }
  {
    auto bad_std_neg = obs;
    bad_std_neg.std_yaw_rad = -0.01;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(bad_std_neg);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }
  {
    auto bad_amb_nan = obs;
    bad_amb_nan.ambiguity = std::numeric_limits<double>::quiet_NaN();
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(bad_amb_nan);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }
  {
    auto bad_amb_neg = obs;
    bad_amb_neg.ambiguity = -0.05;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(bad_amb_neg);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }
  {
    auto bad_src = obs;
    bad_src.source = static_cast<ObservationSource>(99);
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(bad_src);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }
}

TEST(TheiaLibTest, HeartbeatRestartDisagreementLayoutAndStatusSnapshot) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  Config cfg{
      .table_prefix = "/vision",
      .heartbeat_timeout_ms = 250,
      .expected_layout_hash = "0123456789abcdef",
  };
  TheiaVision vision{inst, cfg};

  EXPECT_TRUE(st->pub_options["/vision/gyro_rotation2d"].keepDuplicates);
  EXPECT_EQ(st->sub_options["/vision/fused/observation"].pollStorage, 8u);
  EXPECT_FALSE(vision.IsConnected(UsToNs(1'000'000LL)));
  EXPECT_FALSE(vision.IsHealthy(UsToNs(1'000'000LL)));

  SeedHealthyServer(st, "/vision", /*heartbeat=*/100);
  int64_t now_us = 10'000'000LL;
  PushFusedObs(st, MakeValidObs(now_us - 15'000LL, 4.1, 2.2, 0.04));

  auto est = vision.PollEstimates(wpi::math::Rotation2d{0.25}, UsToNs(now_us));
  ASSERT_EQ(est.size(), 1u);
  EXPECT_DOUBLE_EQ(est[0].pose2d.X().value(), 4.1);
  EXPECT_DOUBLE_EQ(est[0].pose3d.Z().value(), 0.04);
  EXPECT_EQ(est[0].tag_ids, (std::vector<int32_t>{5, 11}));
  EXPECT_EQ(st->flush_count, 1);
  EXPECT_EQ(st->published_rotations.size(), 1u);
  EXPECT_TRUE(vision.IsConnected(UsToNs(now_us)));
  EXPECT_TRUE(vision.IsHealthy(UsToNs(now_us)));

  const SystemStatus status = vision.GetStatus(UsToNs(now_us + 20'000LL));
  EXPECT_TRUE(status.connected);
  EXPECT_TRUE(status.server_healthy);
  EXPECT_TRUE(status.healthy);
  EXPECT_FALSE(status.disagreement_alert);
  EXPECT_DOUBLE_EQ(status.disagreement_m, 0.02);
  EXPECT_DOUBLE_EQ(status.disagreement_deg, 0.4);
  EXPECT_EQ(status.field_layout_name, "2026-rebuilt");
  EXPECT_EQ(status.field_layout_version, "2026.1");
  EXPECT_EQ(status.field_layout_hash, "0123456789abcdef");
  EXPECT_TRUE(status.layout_matches_expected);
  EXPECT_EQ(status.contributing_cameras.size(), 2u);
  EXPECT_EQ(status.latest_heartbeat, 100);
  EXPECT_EQ(status.heartbeat_age_ms, 20);
  EXPECT_EQ(status.accepted_count, 1u);
  EXPECT_EQ(status.rejected_count, 0u);
  EXPECT_EQ(status.last_rejection_reason, RejectionReason::kNone);

  // Disagreement alert drains queue and records kDisagreementAlert.
  st->bools["/vision/fused/disagreement_alert"] = true;
  now_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 101;
  PushFusedObs(st, MakeValidObs(now_us - 10'000LL, 9.9));
  EXPECT_TRUE(
      vision.PollEstimates(wpi::math::Rotation2d{0.25}, UsToNs(now_us)).empty());
  EXPECT_TRUE(st->raw_queues["/vision/fused/observation"].empty());
  EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kDisagreementAlert);
  EXPECT_EQ(vision.RejectedCount(), 1u);
  st->bools["/vision/fused/disagreement_alert"] = false;

  // Layout hash mismatch fails closed with kLayoutHashMismatch.
  st->strings["/vision/field_layout_hash"] = "deadbeefcafebabe";
  now_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 102;
  PushFusedObs(st, MakeValidObs(now_us - 10'000LL, 8.8));
  EXPECT_TRUE(
      vision.PollEstimates(wpi::math::Rotation2d{0.25}, UsToNs(now_us)).empty());
  EXPECT_FALSE(vision.LayoutMatchesExpected());
  EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kLayoutHashMismatch);
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";

  // Heartbeat stalls > 250 ms -> disconnected AND unhealthy despite retained
  // /vision/healthy == true!
  now_us += 300'000LL;
  PushFusedObs(st, MakeValidObs(now_us - 10'000LL, 5.5));
  EXPECT_TRUE(
      vision.PollEstimates(wpi::math::Rotation2d{0.25}, UsToNs(now_us)).empty());
  EXPECT_FALSE(vision.IsConnected(UsToNs(now_us)));
  EXPECT_TRUE(vision.IsServerHealthy());
  EXPECT_FALSE(vision.IsHealthy(UsToNs(now_us)));
  EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kNotConnected);

  // Mid-match server restart: heartbeat resets from 102 back to 1!
  // Must recover immediately and accept fresh observations even if the
  // restarted server clock is slightly behind the old watermark.
  now_us += 20'000LL;
  st->ints["/vision/heartbeat"] = 1;
  PushFusedObs(st, MakeValidObs(now_us - 10'000LL, 6.2));
  est = vision.PollEstimates(wpi::math::Rotation2d{0.30}, UsToNs(now_us));
  ASSERT_EQ(est.size(), 1u);
  EXPECT_DOUBLE_EQ(est[0].pose2d.X().value(), 6.2);
  EXPECT_TRUE(vision.IsConnected(UsToNs(now_us)));
  EXPECT_EQ(vision.LatestHeartbeat(), 1);
}

TEST(TheiaLibTest, SafetyGatesSourceClampAndAirborneZ) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{inst, Config{}};
  SeedHealthyServer(st, "/vision", /*heartbeat=*/1);

  int64_t now_us = 20'000'000LL;
  int64_t hb = 1;
  auto poll_one = [&](const VisionObservation& obs) {
    now_us += 20'000LL;
    st->ints["/vision/heartbeat"] = hb++;
    PushFusedObs(st, obs);
    return vision.PollEstimates(wpi::math::Rotation2d{0.0}, UsToNs(now_us));
  };

  // 1. Demo / Replay / Unknown wire sources blocked by default.
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.source = ObservationSource::kDemo;
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kDisallowedSource);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.source = ObservationSource::kReplay;
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kDisallowedSource);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.source = static_cast<ObservationSource>(42);
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kDisallowedSource);
  }

  // 2. Stale (> 500 ms) and future (> 50 ms) timestamps rejected.
  {
    auto o = MakeValidObs(now_us - 600'000LL);
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kStaleTimestamp);
  }
  {
    auto o = MakeValidObs(now_us + 150'000LL);
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kFutureTimestamp);
  }

  // 3. Non-finite pose, zero quaternion, airborne Z, high ambiguity, low stddev.
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.pose_y_m = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kNonFiniteValues);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.pose_qw = 0.0;
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(),
              RejectionReason::kInvalidQuaternion);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL, 2.0, 2.0, 0.90);
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kPoseOutOfZBounds);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.tag_count = 1;
    o.ambiguity = 0.30;
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kHighAmbiguity);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.std_x_m = 0.0;
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kInvalidStdDevs);
  }
  {
    auto o = MakeValidObs(now_us + 10'000LL);
    o.std_x_m = 0.002;
    EXPECT_TRUE(poll_one(o).empty());
    EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kStdDevBelowFloor);
  }

  // 4. Duplicate capture timestamp rejected.
  {
    const int64_t ts = now_us + 10'000LL;
    auto ok = poll_one(MakeValidObs(ts, 1.5));
    ASSERT_EQ(ok.size(), 1u);
    auto dup = poll_one(MakeValidObs(ts, 1.6));
    EXPECT_TRUE(dup.empty());
    EXPECT_EQ(vision.LastRejectionReason(),
              RejectionReason::kDuplicateTimestamp);
  }

  // 5. Opt-in clamp_std_devs=true + disabled Z gate + allow_demo_source=true.
  TheiaVision relaxed{inst, Config{
                                .min_xy_std_m = 0.02,
                                .min_yaw_std_rad = 0.01,
                                .clamp_std_devs = true,
                                .max_pose_z_m = 0.0,  // disabled
                                .allow_demo_source = true,
                            }};
  st->bools["/vision/demo"] = true;
  st->strings["/vision/source"] = "demo";
  now_us += 20'000LL;
  st->ints["/vision/heartbeat"] = hb++;
  auto demo_obs = MakeValidObs(now_us - 5'000LL, 5.0, 6.0, 1.50);
  demo_obs.source = ObservationSource::kDemo;
  demo_obs.std_x_m = 0.005;
  demo_obs.std_y_m = 0.004;
  demo_obs.std_yaw_rad = 0.001;
  PushFusedObs(st, demo_obs);

  const auto clamped =
      relaxed.PollEstimates(wpi::math::Rotation2d{0.0}, UsToNs(now_us));
  ASSERT_EQ(clamped.size(), 1u);
  EXPECT_DOUBLE_EQ(clamped[0].std_devs[0], 0.02);
  EXPECT_DOUBLE_EQ(clamped[0].std_devs[1], 0.02);
  EXPECT_DOUBLE_EQ(clamped[0].std_devs[2], 0.01);
  EXPECT_DOUBLE_EQ(clamped[0].pose3d.Z().value(), 1.50);
  EXPECT_EQ(clamped[0].source, ObservationSource::kDemo);

  // Even with clamp_std_devs=true, zero/negative stddev still fails closed!
  now_us += 20'000LL;
  st->ints["/vision/heartbeat"] = hb++;
  auto zero_std = MakeValidObs(now_us - 5'000LL);
  zero_std.source = ObservationSource::kDemo;
  zero_std.std_y_m = 0.0;
  PushFusedObs(st, zero_std);
  EXPECT_TRUE(
      relaxed.PollEstimates(wpi::math::Rotation2d{0.0}, UsToNs(now_us)).empty());
  EXPECT_EQ(relaxed.LastRejectionReason(), RejectionReason::kInvalidStdDevs);

  // Diagnostics reset clears counters and last_rejection_reason cleanly.
  relaxed.ResetDiagnostics();
  EXPECT_EQ(relaxed.AcceptedCount(), 0u);
  EXPECT_EQ(relaxed.RejectedCount(), 0u);
  EXPECT_EQ(relaxed.LastRejectionReason(), RejectionReason::kNone);
  EXPECT_EQ(theia::RejectionReasonToString(RejectionReason::kPoseOutOfZBounds),
            "pose_out_of_z_bounds");

  // Non-finite max_pose_z_m (+Inf, -Inf, NaN) must fail closed with
  // kPoseOutOfZBounds instead of silently disabling the airborne Z gate.
  st->bools["/vision/demo"] = false;
  st->strings["/vision/source"] = "live";
  for (double bad_z_limit : {std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
    TheiaVision bad_z_vision{inst, Config{.max_pose_z_m = bad_z_limit}};
    now_us += 20'000LL;
    st->ints["/vision/heartbeat"] = hb++;
    PushFusedObs(st, MakeValidObs(now_us - 5'000LL, 2.0, 2.0, 0.05));
    EXPECT_TRUE(
        bad_z_vision.PollEstimates(wpi::math::Rotation2d{0.0}, UsToNs(now_us))
            .empty())
        << "expected fail-closed rejection for max_pose_z_m=" << bad_z_limit;
    EXPECT_EQ(bad_z_vision.LastRejectionReason(),
              RejectionReason::kPoseOutOfZBounds);
  }
}

struct Minimal2dEstimator {
  int count{0};
  double last_x{0.0};
  void AddVisionMeasurement(const wpi::math::Pose2d& p, wpi::units::second_t) {
    ++count;
    last_x = p.X().value();
  }
};

struct Minimal3dEstimator {
  int count{0};
  double last_z{0.0};
  void AddVisionMeasurement(const wpi::math::Pose3d& p, wpi::units::second_t) {
    ++count;
    last_z = p.Z().value();
  }
};

TEST(TheiaLibTest, UpdatePoseEstimatorSupports2d3dAndCustomEstimators) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{inst, Config{}};
  SeedHealthyServer(st, "/vision", /*heartbeat=*/1);

  int64_t now_us = 30'000'000LL;
  int64_t hb = 1;
  auto push_next = [&](double x_m, double z_m) {
    now_us += 20'000LL;
    st->ints["/vision/heartbeat"] = hb++;
    PushFusedObs(st, MakeValidObs(now_us - 5'000LL, x_m, 2.5, z_m));
  };

  wpi::math::SwerveDrivePoseEstimator<4> swerve2d;
  push_next(1.1, 0.02);
  EXPECT_EQ(
      vision.UpdatePoseEstimator(swerve2d, wpi::math::Rotation2d{0.1}, UsToNs(now_us)),
      1u);
  ASSERT_EQ(swerve2d.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(swerve2d.measurements[0].pose.X().value(), 1.1);

  wpi::math::SwerveDrivePoseEstimator3d<4> swerve3d;
  push_next(2.2, 0.12);
  EXPECT_EQ(
      vision.UpdatePoseEstimator(swerve3d, wpi::math::Rotation2d{0.1}, UsToNs(now_us)),
      1u);
  ASSERT_EQ(swerve3d.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(swerve3d.measurements[0].pose.X().value(), 2.2);
  EXPECT_DOUBLE_EQ(swerve3d.measurements[0].pose.Z().value(), 0.12);
  EXPECT_DOUBLE_EQ(swerve3d.measurements[0].stddevs[2], 0.04);

  wpi::math::DifferentialDrivePoseEstimator diff;
  push_next(3.3, 0.03);
  EXPECT_EQ(
      vision.UpdatePoseEstimator(diff, wpi::math::Rotation2d{0.1}, UsToNs(now_us)),
      1u);
  ASSERT_EQ(diff.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(diff.measurements[0].pose.X().value(), 3.3);

  wpi::math::MecanumDrivePoseEstimator mecanum;
  push_next(4.4, 0.04);
  EXPECT_EQ(
      vision.UpdatePoseEstimator(mecanum, wpi::math::Rotation2d{0.1}, UsToNs(now_us)),
      1u);
  ASSERT_EQ(mecanum.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(mecanum.measurements[0].pose.X().value(), 4.4);

  Minimal2dEstimator min2d;
  push_next(5.5, 0.05);
  EXPECT_EQ(
      vision.UpdatePoseEstimator(min2d, wpi::math::Rotation2d{0.1}, UsToNs(now_us)),
      1u);
  EXPECT_EQ(min2d.count, 1);
  EXPECT_DOUBLE_EQ(min2d.last_x, 5.5);

  Minimal3dEstimator min3d;
  push_next(6.6, 0.18);
  EXPECT_EQ(
      vision.UpdatePoseEstimator(min3d, wpi::math::Rotation2d{0.1}, UsToNs(now_us)),
      1u);
  EXPECT_EQ(min3d.count, 1);
  EXPECT_DOUBLE_EQ(min3d.last_z, 0.18);

  // Default-clock overload uses wpi::nt::Now() in nanoseconds (no 1000x bug!).
  now_us += 20'000LL;
  wpi::nt::g_shim_now_ns = now_us * theia::kNsPerUs;
  st->ints["/vision/heartbeat"] = hb++;
  PushFusedObs(st, MakeValidObs(now_us - 5'000LL, 7.7, 2.5, 0.01));
  EXPECT_EQ(vision.UpdatePoseEstimator(swerve2d, wpi::math::Rotation2d{0.2}),
            1u);
  ASSERT_EQ(swerve2d.measurements.size(), 2u);
  EXPECT_DOUBLE_EQ(swerve2d.measurements[1].pose.X().value(), 7.7);
}

TEST(TheiaLibTest, SimRobotPosePublishingAndMoveSemantics) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{inst, Config{.table_prefix = "/custom"}};

  // Sim pose topic is lazily published (absent until PublishSimRobotPose).
  EXPECT_EQ(st->pub_options.count("/custom/sim/robot_pose"), 0u);

  vision.PublishSimRobotPose(wpi::math::Pose2d{
      wpi::units::meter_t{2.5}, wpi::units::meter_t{3.5},
      wpi::math::Rotation2d{0.4}});
  EXPECT_EQ(st->pub_options.count("/custom/sim/robot_pose"), 1u);
  EXPECT_TRUE(st->pub_options["/custom/sim/robot_pose"].keepDuplicates);
  ASSERT_EQ(st->published_poses3d.size(), 1u);
  EXPECT_EQ(st->published_poses3d[0].first, "/custom/sim/robot_pose");
  EXPECT_DOUBLE_EQ(st->published_poses3d[0].second.X().value(), 2.5);
  EXPECT_DOUBLE_EQ(st->published_poses3d[0].second.Y().value(), 3.5);
  EXPECT_DOUBLE_EQ(st->published_poses3d[0].second.Z().value(), 0.0);

  // Non-finite sim pose is rejected fail-closed (not published).
  vision.PublishSimRobotPose(wpi::math::Pose3d{
      wpi::units::meter_t{std::numeric_limits<double>::quiet_NaN()},
      wpi::units::meter_t{0.0}, wpi::units::meter_t{0.0},
      wpi::math::Rotation3d{}});
  EXPECT_EQ(st->published_poses3d.size(), 1u);

  // Move construction preserves active publishers/subscribers cleanly.
  TheiaVision moved = std::move(vision);
  moved.PublishSimRobotPose(wpi::math::Pose3d{
      wpi::units::meter_t{1.0}, wpi::units::meter_t{2.0},
      wpi::units::meter_t{0.25}, wpi::math::Rotation3d{}});
  ASSERT_EQ(st->published_poses3d.size(), 2u);
  EXPECT_DOUBLE_EQ(st->published_poses3d[1].second.Z().value(), 0.25);
}

TEST(TheiaLibTest, ActiveTagIdsPreservesTagZeroAndSkipsNegativePadding) {
  VisionObservation obs;
  obs.tag_count = 3;
  obs.tag_ids = {0, 4, 12, -1, -1, -1, -1, -1};
  EXPECT_EQ(obs.ActiveTagIds(), (std::vector<int32_t>{0, 4, 12}));

  VisionObservation single_zero;
  single_zero.tag_count = 1;
  single_zero.tag_ids[0] = 0;
  EXPECT_EQ(single_zero.ActiveTagIds(), (std::vector<int32_t>{0}));
}

TEST(TheiaLibTest, TheiaCameraEnforcesCompetitionSafetyGates) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{
      inst,
      Config{
          .max_observation_age_ms = 500,
          .max_future_skew_ms = 50,
          .min_xy_std_m = 0.05,
          .min_yaw_std_rad = 0.02,
          .clamp_std_devs = false,
          .max_single_tag_ambiguity = 0.20,
          .max_pose_z_m = 0.50,
          .allow_demo_source = false,
          .allow_replay_source = false,
      }};
  TheiaCamera cam = vision.GetCamera("Front Left");

  const int64_t cap_us = 10'000'000LL;
  auto make_ok = [&]() {
    VisionObservation o = MakeValidObs(cap_us, 2.0, 3.0, 0.10);
    o.std_x_m = 0.08;
    o.std_y_m = 0.08;
    o.std_yaw_rad = 0.03;
    o.ambiguity = 0.10;
    o.tag_count = 1;
    o.tag_ids[0] = 0;
    return o;
  };

  // Unhealthy camera fails closed.
  st->bools["/vision/Front_Left/healthy"] = false;
  st->raw_latest["/vision/Front_Left/observation"] =
      PackWireViaServerCodec(make_ok());
  EXPECT_FALSE(cam.LatestValidObservation().has_value());

  st->bools["/vision/Front_Left/healthy"] = true;
  ASSERT_TRUE(cam.LatestValidObservation().has_value());
  EXPECT_EQ(cam.LatestValidObservation()->ActiveTagIds(),
            (std::vector<int32_t>{0}));

  // Demo and Replay sources rejected unless allowed in Config.
  {
    auto demo = make_ok();
    demo.source = ObservationSource::kDemo;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(demo);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());

    auto replay = make_ok();
    replay.source = ObservationSource::kReplay;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(replay);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }

  // Single-tag ambiguity gate.
  {
    auto amb = make_ok();
    amb.ambiguity = 0.25;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(amb);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }

  // Airborne Z gate.
  {
    auto high_z = make_ok();
    high_z.pose_z_m = 0.80;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(high_z);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());
  }

  // Stddev floor gate (reject when clamp_std_devs=false, clamp when true).
  {
    auto tiny_std = make_ok();
    tiny_std.std_x_m = 0.01;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(tiny_std);
    EXPECT_FALSE(cam.LatestValidObservation().has_value());

    TheiaVision clamp_vision{
        inst,
        Config{
            .min_xy_std_m = 0.05,
            .min_yaw_std_rad = 0.02,
            .clamp_std_devs = true,
            .allow_demo_source = true,
        }};
    TheiaCamera clamp_cam = clamp_vision.GetCamera("Front Left");
    tiny_std.source = ObservationSource::kDemo;
    st->raw_latest["/vision/Front_Left/observation"] =
        PackWireViaServerCodec(tiny_std);
    const auto clamped = clamp_cam.LatestValidObservation();
    ASSERT_TRUE(clamped.has_value());
    EXPECT_DOUBLE_EQ(clamped->std_x_m, 0.05);
  }

  // Timestamp age & future-skew gating when now_ns is provided.
  st->raw_latest["/vision/Front_Left/observation"] =
      PackWireViaServerCodec(make_ok());
  EXPECT_TRUE(cam.LatestValidObservation(UsToNs(cap_us + 100'000LL)).has_value());
  EXPECT_FALSE(
      cam.LatestValidObservation(UsToNs(cap_us + 600'000LL)).has_value());
  EXPECT_FALSE(
      cam.LatestValidObservation(UsToNs(cap_us - 100'000LL)).has_value());
}

TEST(TheiaLibTest, RefreshHeartbeatLayoutHashNormalizationAnd3dZStdDevs) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{
      inst,
      Config{
          .expected_layout_hash = "0123456789ABCDEF",
          .z_std_scale = 2.5,
          .min_z_std_m = 0.20,
      }};
  EXPECT_EQ(vision.GetConfig().expected_layout_hash, "0123456789abcdef");

  // Disabled-mode pit check: RefreshHeartbeat() updates IsConnected/GetStatus
  // without calling UpdatePoseEstimator() or publishing gyro headings.
  const int64_t t0_us = 20'000'000LL;
  st->ints["/vision/heartbeat"] = 1;
  st->bools["/vision/healthy"] = true;
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";
  EXPECT_FALSE(vision.IsConnected(UsToNs(t0_us)));
  vision.RefreshHeartbeat(UsToNs(t0_us));
  EXPECT_TRUE(vision.IsConnected(UsToNs(t0_us + 50'000LL)));
  EXPECT_TRUE(vision.IsHealthy(UsToNs(t0_us + 50'000LL)));
  EXPECT_TRUE(vision.LayoutMatchesExpected());
  EXPECT_EQ(st->flush_count, 0u);  // No gyro publish during pit check!

  const SystemStatus status = vision.GetStatus(UsToNs(t0_us + 50'000LL));
  EXPECT_TRUE(status.connected);
  EXPECT_TRUE(status.healthy);
  EXPECT_TRUE(status.layout_matches_expected);
  EXPECT_EQ(status.heartbeat_age_ms, 50);

  // Configured z_std_scale & min_z_std_m flow into 3D pose estimators.
  wpi::math::SwerveDrivePoseEstimator3d<4> est3d;
  st->ints["/vision/heartbeat"] = 2;
  VisionObservation obs = MakeValidObs(t0_us + 80'000LL, 3.0, 4.0, 0.05);
  obs.std_x_m = 0.04;
  obs.std_y_m = 0.06;
  obs.std_yaw_rad = 0.02;
  PushFusedObs(st, obs);
  ASSERT_EQ(
      vision.UpdatePoseEstimator(est3d, wpi::math::Rotation2d{0.0},
                                 UsToNs(t0_us + 100'000LL)),
      1u);
  ASSERT_EQ(est3d.measurements.size(), 1u);
  // max(min_z_std_m=0.20, 2.5 * max(0.04, 0.06)=0.15) == 0.20.
  EXPECT_DOUBLE_EQ(est3d.measurements[0].stddevs[2], 0.20);

  // Larger XY stddev where z_std_scale dominates min_z_std_m.
  st->ints["/vision/heartbeat"] = 3;
  VisionObservation obs2 = MakeValidObs(t0_us + 180'000LL, 3.2, 4.1, 0.05);
  obs2.std_x_m = 0.12;
  obs2.std_y_m = 0.08;
  obs2.std_yaw_rad = 0.02;
  PushFusedObs(st, obs2);
  ASSERT_EQ(
      vision.UpdatePoseEstimator(est3d, wpi::math::Rotation2d{0.0},
                                 UsToNs(t0_us + 200'000LL)),
      1u);
  ASSERT_EQ(est3d.measurements.size(), 2u);
  // max(0.20, 2.5 * 0.12=0.30) == 0.30.
  EXPECT_DOUBLE_EQ(est3d.measurements[1].stddevs[2], 0.30);

  // Negative now_ns fails closed without signed subtraction overflow.
  const auto neg_ns = wpi::units::nanosecond_t{-5'000'000'000.0};
  EXPECT_FALSE(vision.IsHeartbeatAlive(neg_ns));
  VisionObservation obs3 = MakeValidObs(std::numeric_limits<int64_t>::max(),
                                        3.2, 4.1, 0.05);
  PushFusedObs(st, obs3);
  EXPECT_TRUE(vision.PollEstimates(wpi::math::Rotation2d{0.0}, neg_ns).empty());
  auto cam = vision.GetCamera("cam0");
  st->bools["/vision/cam0/healthy"] = true;
  st->raw_latest["/vision/cam0/observation"] = PackWireViaServerCodec(obs2);
  EXPECT_FALSE(cam.LatestValidObservation(neg_ns).has_value());

  // PoseEstimate::StdDevs3d(scale, min) rejects non-finite / non-positive overrides.
  PoseEstimate est_probe;
  est_probe.std_devs = {0.05, 0.08, 0.02};
  const auto safe3d = est_probe.StdDevs3d(
      std::numeric_limits<double>::quiet_NaN(), -1.0);
  EXPECT_TRUE(std::isfinite(safe3d[2]));
  EXPECT_DOUBLE_EQ(safe3d[2], 0.08);
}

TEST(TheiaLibTest,
     SendChassisVelocitiesWireParityLazyKeepDuplicatesAndCombinedPoll) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{inst, Config{.table_prefix = "/team/vision"}};
  // Lazy publisher: constructing TheiaVision must NOT publish /chassis_speeds.
  EXPECT_EQ(st->pub_options.count("/team/vision/chassis_speeds"), 0u);
  EXPECT_TRUE(st->published_chassis_velocities.empty());

  // Non-finite velocities fail closed without initializing the publisher.
  vision.SendChassisVelocities(std::numeric_limits<double>::quiet_NaN(), 0.0,
                               0.0);
  vision.SendChassisSpeeds(0.0, std::numeric_limits<double>::infinity(), 0.0);
  vision.SendChassisVelocities(theia::ChassisVelocities{
      wpi::units::meters_per_second_t{1.0},
      wpi::units::meters_per_second_t{0.0},
      wpi::units::radians_per_second_t{
          -std::numeric_limits<double>::infinity()}});
  EXPECT_EQ(st->pub_options.count("/team/vision/chassis_speeds"), 0u);
  EXPECT_TRUE(st->published_chassis_velocities.empty());
  EXPECT_EQ(st->flush_count, 0);

  // Valid struct publish initializes lazily with keepDuplicates=true and
  // byte-exact wire parity against adapters/networktables/nt4_wire.
  vision.SendChassisVelocities(theia::ChassisVelocities{
      wpi::units::meters_per_second_t{3.5},
      wpi::units::meters_per_second_t{-1.25},
      wpi::units::radians_per_second_t{2.0}});
  ASSERT_EQ(st->pub_options.count("/team/vision/chassis_speeds"), 1u);
  EXPECT_TRUE(st->pub_options["/team/vision/chassis_speeds"].keepDuplicates);
  ASSERT_EQ(st->published_chassis_velocities.size(), 1u);
  EXPECT_EQ(st->flush_count, 1);

  const auto& raw = st->raw_latest.at("/team/vision/chassis_speeds");
  ASSERT_EQ(raw.size(), vision::nt4::kWpilibChassisSpeedsBytes);
  const auto decoded =
      vision::nt4::DecodeWpilibChassisSpeedsStruct(raw.data(), raw.size());
  ASSERT_TRUE(decoded.has_value());
  EXPECT_DOUBLE_EQ(decoded->vx_mps, 3.5);
  EXPECT_DOUBLE_EQ(decoded->vy_mps, -1.25);
  EXPECT_DOUBLE_EQ(decoded->omega_rad_s, 2.0);

  // Units and scalar overloads + SendChassisSpeeds aliases.
  vision.SendChassisSpeeds(wpi::units::meters_per_second_t{-0.5},
                           wpi::units::meters_per_second_t{0.75},
                           wpi::units::radians_per_second_t{-1.5});
  vision.SendChassisSpeeds(1.2, 0.3, -0.4);
  ASSERT_EQ(st->published_chassis_velocities.size(), 3u);
  EXPECT_DOUBLE_EQ(st->published_chassis_velocities[1].second.vx.value(), -0.5);
  EXPECT_DOUBLE_EQ(st->published_chassis_velocities[2].second.omega.value(),
                   -0.4);
  EXPECT_EQ(st->flush_count, 3);

  // Combined UpdatePoseEstimator(estimator, heading, velocities, now_ns) sends
  // BOTH gyro and chassis velocities with a single NT4 Flush() call.
  const int64_t t_us = 30'000'000LL;
  SeedHealthyServer(st, "/team/vision", /*heartbeat=*/1);
  PushFusedObs(st, MakeValidObs(t_us - 10'000LL, 4.0, 2.5, 0.05),
               "/team/vision");

  wpi::math::SwerveDrivePoseEstimator<4> estimator;
  const int flushes_before = st->flush_count;
  const size_t applied = vision.UpdatePoseEstimator(
      estimator, wpi::math::Rotation2d{0.75},
      theia::ChassisVelocities{wpi::units::meters_per_second_t{2.0},
                               wpi::units::meters_per_second_t{0.5},
                               wpi::units::radians_per_second_t{-0.25}},
      UsToNs(t_us));
  EXPECT_EQ(applied, 1u);
  EXPECT_EQ(estimator.measurements.size(), 1u);
  EXPECT_EQ(st->flush_count, flushes_before + 1);
  ASSERT_FALSE(st->published_rotations.empty());
  EXPECT_DOUBLE_EQ(st->published_rotations.back().second, 0.75);
  EXPECT_DOUBLE_EQ(st->published_chassis_velocities.back().second.vx.value(),
                   2.0);

  // Negative now_ns still fails closed and drains queued observations.
  PushFusedObs(st, MakeValidObs(t_us + 20'000LL, 4.1, 2.5, 0.05),
               "/team/vision");
  const auto bad = vision.PollEstimates(
      wpi::math::Rotation2d{0.8},
      theia::ChassisVelocities{wpi::units::meters_per_second_t{1.0},
                               wpi::units::meters_per_second_t{0.0},
                               wpi::units::radians_per_second_t{0.0}},
      wpi::units::nanosecond_t{-1.0});
  EXPECT_TRUE(bad.empty());
  EXPECT_EQ(vision.LastRejectionReason(), RejectionReason::kNotConnected);
  EXPECT_TRUE(st->raw_queues["/team/vision/fused/observation"].empty());
}

TEST(TheiaLibTest, TheiaCameraPollEstimatesAndUpdatePoseEstimatorSafetyGates) {
  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  TheiaVision vision{
      inst,
      Config{
          .expected_layout_hash = "0123456789ABCDEF",
          .min_xy_std_m = 0.03,
          .min_yaw_std_rad = 0.01,
          .z_std_scale = 2.0,
          .min_z_std_m = 0.15,
          .max_single_tag_ambiguity = 0.20,
          .max_pose_z_m = 0.50,
          .allow_demo_source = false,
          .allow_replay_source = false,
      }};
  TheiaCamera cam = vision.GetCamera("Front Left");

  auto push_cam_obs = [&](const VisionObservation& obs) {
    auto bytes = PackWireViaServerCodec(obs);
    const int64_t ts_ns = obs.CaptureTimeNsInt64();
    st->raw_latest["/vision/Front_Left/observation"] = bytes;
    st->raw_queues["/vision/Front_Left/observation"].push_back(
        wpi::nt::Timestamped<std::vector<uint8_t>>{ts_ns, ts_ns,
                                                   std::move(bytes)});
  };

  const int64_t t0_us = 40'000'000LL;
  st->bools["/vision/Front_Left/healthy"] = true;
  st->strings["/vision/source"] = "live";
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";

  // 1. No camera heartbeat -> fail closed (kNotConnected) and drain queue.
  push_cam_obs(MakeValidObs(t0_us - 10'000LL, 2.0, 3.0, 0.05));
  EXPECT_TRUE(cam.PollEstimates(UsToNs(t0_us)).empty());
  EXPECT_EQ(cam.LastRejectionReason(), RejectionReason::kNotConnected);
  EXPECT_EQ(cam.RejectedCount(), 1u);
  EXPECT_FALSE(cam.IsConnected(UsToNs(t0_us)));
  EXPECT_TRUE(st->raw_queues["/vision/Front_Left/observation"].empty());

  // 2. Advance camera heartbeat -> accepted into 2D & 3D pose estimators.
  st->ints["/vision/Front_Left/heartbeat"] = 10;
  cam.RefreshHeartbeat(UsToNs(t0_us));
  EXPECT_TRUE(cam.IsConnected(UsToNs(t0_us + 50'000LL)));

  wpi::math::SwerveDrivePoseEstimator<4> est2d;
  wpi::math::SwerveDrivePoseEstimator3d<4> est3d;
  VisionObservation ok1 = MakeValidObs(t0_us + 40'000LL, 2.1, 3.2, 0.06);
  ok1.std_x_m = 0.05;
  ok1.std_y_m = 0.06;
  ok1.std_yaw_rad = 0.02;
  push_cam_obs(ok1);
  EXPECT_EQ(cam.UpdatePoseEstimator(est2d, UsToNs(t0_us + 50'000LL)), 1u);
  ASSERT_EQ(est2d.measurements.size(), 1u);
  EXPECT_DOUBLE_EQ(est2d.measurements[0].pose.X().value(), 2.1);
  EXPECT_EQ(cam.AcceptedCount(), 1u);

  // Duplicate timestamp rejected.
  push_cam_obs(ok1);
  EXPECT_EQ(cam.UpdatePoseEstimator(est2d, UsToNs(t0_us + 60'000LL)), 0u);
  EXPECT_EQ(cam.LastRejectionReason(), RejectionReason::kDuplicateTimestamp);

  // 3D estimator receives z_std_scale/min_z_std_m from Config.
  VisionObservation ok2 = MakeValidObs(t0_us + 70'000LL, 2.2, 3.3, 0.07);
  ok2.std_x_m = 0.10;
  ok2.std_y_m = 0.08;
  ok2.std_yaw_rad = 0.02;
  push_cam_obs(ok2);
  EXPECT_EQ(cam.UpdatePoseEstimator(est3d, UsToNs(t0_us + 80'000LL)), 1u);
  ASSERT_EQ(est3d.measurements.size(), 1u);
  // max(min_z_std_m=0.15, 2.0 * max(0.10, 0.08)=0.20) == 0.20.
  EXPECT_DOUBLE_EQ(est3d.measurements[0].stddevs[2], 0.20);

  // 3. Unhealthy / quarantined camera -> kUnhealthy.
  st->bools["/vision/Front_Left/healthy"] = false;
  push_cam_obs(MakeValidObs(t0_us + 90'000LL, 2.3, 3.4, 0.05));
  EXPECT_TRUE(cam.PollEstimates(UsToNs(t0_us + 100'000LL)).empty());
  EXPECT_EQ(cam.LastRejectionReason(), RejectionReason::kUnhealthy);
  st->bools["/vision/Front_Left/healthy"] = true;

  // 4. Layout hash mismatch -> kLayoutHashMismatch (also gates LatestValidObservation).
  st->strings["/vision/field_layout_hash"] = "deadbeefdeadbeef";
  EXPECT_FALSE(cam.LayoutMatchesExpected());
  EXPECT_FALSE(cam.LatestValidObservation().has_value());
  push_cam_obs(MakeValidObs(t0_us + 110'000LL, 2.3, 3.4, 0.05));
  EXPECT_TRUE(cam.PollEstimates(UsToNs(t0_us + 120'000LL)).empty());
  EXPECT_EQ(cam.LastRejectionReason(), RejectionReason::kLayoutHashMismatch);
  st->strings["/vision/field_layout_hash"] = "0123456789abcdef";

  // 5. Global demo topic lockout -> kDisallowedSource.
  st->bools["/vision/demo"] = true;
  EXPECT_FALSE(cam.LatestValidObservation().has_value());
  push_cam_obs(MakeValidObs(t0_us + 130'000LL, 2.3, 3.4, 0.05));
  EXPECT_TRUE(cam.PollEstimates(UsToNs(t0_us + 140'000LL)).empty());
  EXPECT_EQ(cam.LastRejectionReason(), RejectionReason::kDisallowedSource);
  st->bools["/vision/demo"] = false;

  // 6. Camera heartbeat reset (10 -> 1) clears duplicate-timestamp watermark.
  st->ints["/vision/Front_Left/heartbeat"] = 1;
  push_cam_obs(MakeValidObs(t0_us + 50'000LL, 2.4, 3.5, 0.05));
  const auto post_restart = cam.PollEstimates(UsToNs(t0_us + 150'000LL));
  ASSERT_EQ(post_restart.size(), 1u);
  EXPECT_DOUBLE_EQ(post_restart[0].pose2d.X().value(), 2.4);

  cam.ResetDiagnostics();
  EXPECT_EQ(cam.AcceptedCount(), 0u);
  EXPECT_EQ(cam.RejectedCount(), 0u);
  EXPECT_EQ(cam.LastRejectionReason(), RejectionReason::kNone);
}

}  // namespace
