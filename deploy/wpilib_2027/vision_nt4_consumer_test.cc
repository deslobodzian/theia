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

#define VISION_WPILIB_2027_SHIM 1

namespace wpi {

template <typename T, size_t N>
using array = std::array<T, N>;

namespace units {

struct nanosecond_t {
  double val{0.0};
  constexpr nanosecond_t() = default;
  constexpr explicit nanosecond_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

struct second_t {
  double val{0.0};
  constexpr second_t() = default;
  constexpr explicit second_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

struct meter_t {
  double val{0.0};
  constexpr meter_t() = default;
  constexpr explicit meter_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

}  // namespace units

namespace math {

struct Quaternion {
  double w{1.0};
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double W() const noexcept { return w; }
  double X() const noexcept { return x; }
  double Y() const noexcept { return y; }
  double Z() const noexcept { return z; }
};

struct Rotation2d {
  double radians{0.0};
  Rotation2d() = default;
  explicit Rotation2d(double r) : radians(r) {}
  double Radians() const noexcept { return radians; }
};

struct Pose2d {
  double x{0.0};
  double y{0.0};
  Rotation2d rotation{};
  double X() const noexcept { return x; }
  double Y() const noexcept { return y; }
  const Rotation2d& Rotation() const noexcept { return rotation; }
};

struct Translation3d {
  units::meter_t x;
  units::meter_t y;
  units::meter_t z;
};

struct Rotation3d {
  Quaternion q;
  double YawRadians() const noexcept {
    const double siny = 2.0 * (q.w * q.z + q.x * q.y);
    const double cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return std::atan2(siny, cosy);
  }
};

struct Pose3d {
  Translation3d translation;
  Rotation3d rotation;
  Pose2d ToPose2d() const noexcept {
    return Pose2d{translation.x.value(), translation.y.value(),
                  Rotation2d{rotation.YawRadians()}};
  }
};

template <size_t NumModules>
class SwerveDrivePoseEstimator {
 public:
  struct Measurement {
    Pose2d pose;
    units::second_t timestamp;
    wpi::array<double, 3> stddevs;
  };

  void AddVisionMeasurement(const Pose2d& pose, units::second_t timestamp,
                            const wpi::array<double, 3>& stddevs) {
    measurements.push_back(Measurement{pose, timestamp, stddevs});
  }

  std::vector<Measurement> measurements;
};

}  // namespace math

namespace util {

template <typename T>
struct Struct;

}  // namespace util

namespace nt {

inline int64_t g_shim_now_us = 1'000'000LL;
inline int64_t Now() { return g_shim_now_us; }

struct PubSubOptions {
  bool keepDuplicates{false};
  unsigned int pollStorage{0};
};

template <typename T>
struct TimestampedObject {
  int64_t timestamp{0};
  T value{};
};

struct MockNtState {
  std::map<std::string, std::vector<TimestampedObject<std::vector<uint8_t>>>>
      raw_queues;
  std::map<std::string, int64_t> ints;
  std::map<std::string, bool> bools;
  std::map<std::string, std::string> strings;
  std::vector<std::pair<std::string, double>> published_rotations;
  std::map<std::string, PubSubOptions> pub_options;
  std::map<std::string, PubSubOptions> sub_options;
  int flush_count{0};
};

template <typename T>
class StructSubscriber {
 public:
  StructSubscriber() = default;
  StructSubscriber(std::shared_ptr<MockNtState> state, std::string name,
                   T default_val)
      : state_(std::move(state)),
        name_(std::move(name)),
        default_val_(std::move(default_val)) {}

  std::vector<TimestampedObject<T>> ReadQueue() const {
    std::vector<TimestampedObject<T>> out;
    if (!state_) return out;
    auto& q = state_->raw_queues[name_];
    for (const auto& item : q) {
      out.push_back(TimestampedObject<T>{
          item.timestamp, wpi::util::Struct<T>::Unpack(item.value)});
    }
    q.clear();
    return out;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  T default_val_{};
};

template <typename T>
class StructPublisher {
 public:
  StructPublisher() = default;
  StructPublisher(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}

  void Set(const T& value) {
    if (!state_) return;
    if constexpr (std::is_same_v<T, wpi::math::Rotation2d>) {
      state_->published_rotations.emplace_back(name_, value.Radians());
    }
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

template <typename T>
class StructTopic {
 public:
  StructTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}

  StructSubscriber<T> Subscribe(const T& default_val,
                                PubSubOptions options = {}) {
    state_->sub_options[name_] = options;
    return StructSubscriber<T>{state_, name_, default_val};
  }

  StructPublisher<T> Publish(PubSubOptions options = {}) {
    state_->pub_options[name_] = options;
    return StructPublisher<T>{state_, name_};
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class IntegerSubscriber {
 public:
  IntegerSubscriber() = default;
  IntegerSubscriber(std::shared_ptr<MockNtState> state, std::string name,
                    int64_t def)
      : state_(std::move(state)), name_(std::move(name)), def_(def) {}
  int64_t Get() const {
    auto it = state_->ints.find(name_);
    return it != state_->ints.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  int64_t def_{0};
};

class IntegerTopic {
 public:
  IntegerTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  IntegerSubscriber Subscribe(int64_t def) {
    return IntegerSubscriber{state_, name_, def};
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class BooleanSubscriber {
 public:
  BooleanSubscriber() = default;
  BooleanSubscriber(std::shared_ptr<MockNtState> state, std::string name,
                    bool def)
      : state_(std::move(state)), name_(std::move(name)), def_(def) {}
  bool Get() const {
    auto it = state_->bools.find(name_);
    return it != state_->bools.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  bool def_{false};
};

class BooleanTopic {
 public:
  BooleanTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  BooleanSubscriber Subscribe(bool def) {
    return BooleanSubscriber{state_, name_, def};
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class StringSubscriber {
 public:
  StringSubscriber() = default;
  StringSubscriber(std::shared_ptr<MockNtState> state, std::string name,
                   std::string def)
      : state_(std::move(state)),
        name_(std::move(name)),
        def_(std::move(def)) {}
  std::string Get() const {
    auto it = state_->strings.find(name_);
    return it != state_->strings.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  std::string def_;
};

class StringTopic {
 public:
  StringTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  StringSubscriber Subscribe(std::string def) {
    return StringSubscriber{state_, name_, std::move(def)};
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class NetworkTableInstance {
 public:
  NetworkTableInstance() : state_(std::make_shared<MockNtState>()) {}
  static NetworkTableInstance GetDefault() { return NetworkTableInstance{}; }

  template <typename T>
  StructTopic<T> GetStructTopic(std::string name) const {
    return StructTopic<T>{state_, std::move(name)};
  }
  IntegerTopic GetIntegerTopic(std::string name) const {
    return IntegerTopic{state_, std::move(name)};
  }
  BooleanTopic GetBooleanTopic(std::string name) const {
    return BooleanTopic{state_, std::move(name)};
  }
  StringTopic GetStringTopic(std::string name) const {
    return StringTopic{state_, std::move(name)};
  }
  void Flush() const { ++state_->flush_count; }

  std::shared_ptr<MockNtState> state() const { return state_; }

 private:
  std::shared_ptr<MockNtState> state_;
};

}  // namespace nt
}  // namespace wpi

#include "deploy/wpilib_2027/VisionNt4Consumer.hpp"

namespace {

using vision::wpilib2027::VisionNt4Consumer;
using vision::wpilib2027::VisionNt4ConsumerConfig;
using vision::wpilib2027::VisionObservation;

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

}  // namespace
