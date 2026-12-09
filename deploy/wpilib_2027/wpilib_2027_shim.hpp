#pragma once

// Lightweight WPILib 2027 (SystemCore) wpi:: namespace shim used only by
// in-repo unit and pyntcore-interop tests of VisionNt4Consumer.hpp.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef VISION_WPILIB_2027_SHIM
#define VISION_WPILIB_2027_SHIM 1
#endif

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
  static constexpr double kMinQuaternionNorm = 1e-12;
  Quaternion q;
  double YawRadians() const noexcept {
    const double n =
        std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (!(n > kMinQuaternionNorm)) return 0.0;
    const double w = q.w / n;
    const double x = q.x / n;
    const double y = q.y / n;
    const double z = q.z / n;
    const double siny = 2.0 * (w * z + x * y);
    const double cosy = 1.0 - 2.0 * (y * y + z * z);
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

inline constexpr int64_t kDefaultShimNowUs = 1'000'000LL;
inline int64_t g_shim_now_us = kDefaultShimNowUs;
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
