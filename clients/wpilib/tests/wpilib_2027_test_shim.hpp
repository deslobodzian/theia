#pragma once

// Lightweight WPILib 2027 (SystemCore) wpi:: namespace test shim used ONLY by
// hermetic in-repo Bazel unit tests (`//clients/wpilib:theialib_test`).
// Mirrors official WPILib 2027 namespaces, nanosecond NT4 clock units,
// move-only Subscriber/Publisher semantics, and 2D/3D pose estimator APIs.

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef THEIA_WPILIB_SHIM
#define THEIA_WPILIB_SHIM 1
#endif

namespace wpi {

class RobotBase {
 public:
  inline static bool g_is_simulation = false;
  static bool IsSimulation() noexcept { return g_is_simulation; }
};

namespace util {

struct empty_array_t {};
inline constexpr empty_array_t empty_array{};

template <typename T, size_t N>
class array : public std::array<T, N> {
 public:
  constexpr explicit array(empty_array_t) {}

  template <std::convertible_to<T>... Ts>
    requires(1 + sizeof...(Ts) == N)
  constexpr array(T arg, Ts&&... args)
      : std::array<T, N>{std::forward<T>(arg), std::forward<Ts>(args)...} {}

  constexpr array(const array&) = default;
  constexpr array& operator=(const array&) = default;
  constexpr array(array&&) = default;
  constexpr array& operator=(array&&) = default;

  constexpr array(const std::array<T, N>& rhs) : std::array<T, N>(rhs) {}
  constexpr array(std::array<T, N>&& rhs) : std::array<T, N>(std::move(rhs)) {}
};

template <typename T, typename... I>
struct Struct {};

}  // namespace util

namespace units {

inline constexpr double kNsPerSecond = 1e9;
inline constexpr double kNsPerMillisecond = 1e6;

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
  constexpr operator nanosecond_t() const noexcept {
    return nanosecond_t{val * kNsPerSecond};
  }
};

struct millisecond_t {
  double val{0.0};
  constexpr millisecond_t() = default;
  constexpr explicit millisecond_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
  constexpr operator nanosecond_t() const noexcept {
    return nanosecond_t{val * kNsPerMillisecond};
  }
};

struct meter_t {
  double val{0.0};
  constexpr meter_t() = default;
  constexpr explicit meter_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

struct radian_t {
  double val{0.0};
  constexpr radian_t() = default;
  constexpr explicit radian_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

struct meters_per_second_t {
  double val{0.0};
  constexpr meters_per_second_t() = default;
  constexpr explicit meters_per_second_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

struct radians_per_second_t {
  double val{0.0};
  constexpr radians_per_second_t() = default;
  constexpr explicit radians_per_second_t(double v) : val(v) {}
  constexpr double value() const noexcept { return val; }
};

}  // namespace units

namespace math {

class Quaternion {
 public:
  constexpr Quaternion() = default;
  constexpr Quaternion(double w, double x, double y, double z)
      : w_(w), x_(x), y_(y), z_(z) {}
  constexpr double W() const noexcept { return w_; }
  constexpr double X() const noexcept { return x_; }
  constexpr double Y() const noexcept { return y_; }
  constexpr double Z() const noexcept { return z_; }

 private:
  double w_{1.0};
  double x_{0.0};
  double y_{0.0};
  double z_{0.0};
};

class Rotation2d {
 public:
  constexpr Rotation2d() = default;
  constexpr explicit Rotation2d(units::radian_t r) : radians_(r.value()) {}
  constexpr explicit Rotation2d(double r) : radians_(r) {}
  constexpr units::radian_t Radians() const noexcept {
    return units::radian_t{radians_};
  }

 private:
  double radians_{0.0};
};

class Translation2d {
 public:
  constexpr Translation2d() = default;
  constexpr Translation2d(units::meter_t x, units::meter_t y) : x_(x), y_(y) {}
  constexpr units::meter_t X() const noexcept { return x_; }
  constexpr units::meter_t Y() const noexcept { return y_; }

 private:
  units::meter_t x_{0.0};
  units::meter_t y_{0.0};
};

class Pose2d {
 public:
  constexpr Pose2d() = default;
  constexpr Pose2d(Translation2d translation, Rotation2d rotation)
      : translation_(translation), rotation_(rotation) {}
  constexpr Pose2d(units::meter_t x, units::meter_t y, Rotation2d rotation)
      : translation_(x, y), rotation_(rotation) {}
  constexpr units::meter_t X() const noexcept { return translation_.X(); }
  constexpr units::meter_t Y() const noexcept { return translation_.Y(); }
  constexpr const Translation2d& Translation() const noexcept {
    return translation_;
  }
  constexpr const Rotation2d& Rotation() const noexcept { return rotation_; }

 private:
  Translation2d translation_{};
  Rotation2d rotation_{};
};

class Translation3d {
 public:
  constexpr Translation3d() = default;
  constexpr Translation3d(units::meter_t x, units::meter_t y, units::meter_t z)
      : x_(x), y_(y), z_(z) {}
  constexpr units::meter_t X() const noexcept { return x_; }
  constexpr units::meter_t Y() const noexcept { return y_; }
  constexpr units::meter_t Z() const noexcept { return z_; }

 private:
  units::meter_t x_{0.0};
  units::meter_t y_{0.0};
  units::meter_t z_{0.0};
};

class Rotation3d {
 public:
  static constexpr double kMinQuaternionNorm = 1e-12;
  constexpr Rotation3d() = default;
  constexpr explicit Rotation3d(const Quaternion& q) : q_(q) {}
  explicit Rotation3d(const Rotation2d& yaw) {
    const double half = yaw.Radians().value() * 0.5;
    q_ = Quaternion{std::cos(half), 0.0, 0.0, std::sin(half)};
  }
  constexpr const Quaternion& GetQuaternion() const noexcept { return q_; }
  double YawRadians() const noexcept {
    const double n = std::sqrt(q_.W() * q_.W() + q_.X() * q_.X() +
                               q_.Y() * q_.Y() + q_.Z() * q_.Z());
    if (!(n > kMinQuaternionNorm)) return 0.0;
    const double w = q_.W() / n;
    const double x = q_.X() / n;
    const double y = q_.Y() / n;
    const double z = q_.Z() / n;
    const double siny = 2.0 * (w * z + x * y);
    const double cosy = 1.0 - 2.0 * (y * y + z * z);
    return std::atan2(siny, cosy);
  }

 private:
  Quaternion q_{};
};

class Pose3d {
 public:
  constexpr Pose3d() = default;
  constexpr Pose3d(Translation3d translation, Rotation3d rotation)
      : translation_(translation), rotation_(rotation) {}
  constexpr Pose3d(units::meter_t x, units::meter_t y, units::meter_t z,
                   Rotation3d rotation)
      : translation_(x, y, z), rotation_(rotation) {}
  explicit Pose3d(const Pose2d& pose)
      : translation_(pose.X(), pose.Y(), units::meter_t{0.0}),
        rotation_(pose.Rotation()) {}
  constexpr units::meter_t X() const noexcept { return translation_.X(); }
  constexpr units::meter_t Y() const noexcept { return translation_.Y(); }
  constexpr units::meter_t Z() const noexcept { return translation_.Z(); }
  constexpr const Translation3d& Translation() const noexcept {
    return translation_;
  }
  constexpr const Rotation3d& Rotation() const noexcept { return rotation_; }
  Pose2d ToPose2d() const noexcept {
    return Pose2d{translation_.X(), translation_.Y(),
                  Rotation2d{rotation_.YawRadians()}};
  }

 private:
  Translation3d translation_{};
  Rotation3d rotation_{};
};

struct ChassisVelocities {
  units::meters_per_second_t vx{0.0};
  units::meters_per_second_t vy{0.0};
  units::radians_per_second_t omega{0.0};
};

template <size_t NumModules>
class SwerveDrivePoseEstimator {
 public:
  struct Measurement {
    Pose2d pose;
    units::second_t timestamp;
    wpi::util::array<double, 3> stddevs;
  };

  void AddVisionMeasurement(const Pose2d& pose, units::second_t timestamp,
                            const wpi::util::array<double, 3>& stddevs) {
    measurements.push_back(Measurement{pose, timestamp, stddevs});
  }

  std::vector<Measurement> measurements;
};

template <size_t NumModules>
class SwerveDrivePoseEstimator3d {
 public:
  struct Measurement {
    Pose3d pose;
    units::second_t timestamp;
    wpi::util::array<double, 4> stddevs;
  };

  void AddVisionMeasurement(const Pose3d& pose, units::second_t timestamp,
                            const wpi::util::array<double, 4>& stddevs) {
    measurements.push_back(Measurement{pose, timestamp, stddevs});
  }

  std::vector<Measurement> measurements;
};

class DifferentialDrivePoseEstimator {
 public:
  struct Measurement {
    Pose2d pose;
    units::second_t timestamp;
    wpi::util::array<double, 3> stddevs;
  };

  void AddVisionMeasurement(const Pose2d& pose, units::second_t timestamp,
                            const wpi::util::array<double, 3>& stddevs) {
    measurements.push_back(Measurement{pose, timestamp, stddevs});
  }

  std::vector<Measurement> measurements;
};

class MecanumDrivePoseEstimator {
 public:
  struct Measurement {
    Pose2d pose;
    units::second_t timestamp;
    wpi::util::array<double, 3> stddevs;
  };

  void AddVisionMeasurement(const Pose2d& pose, units::second_t timestamp,
                            const wpi::util::array<double, 3>& stddevs) {
    measurements.push_back(Measurement{pose, timestamp, stddevs});
  }

  std::vector<Measurement> measurements;
};

}  // namespace math

namespace nt {

// WPILib 2027 (SystemCore) wpi::nt::Now() returns monotonic nanoseconds.
inline constexpr int64_t kDefaultShimNowNs = 1'000'000'000LL;
inline int64_t g_shim_now_ns = kDefaultShimNowNs;
inline int64_t Now() { return g_shim_now_ns; }

struct PubSubOptions {
  bool keepDuplicates{false};
  unsigned int pollStorage{0};
};

template <typename T>
struct Timestamped {
  int64_t time{0};
  int64_t serverTime{0};
  T value{};
};

struct MockNtState {
  std::map<std::string, std::vector<Timestamped<std::vector<uint8_t>>>>
      raw_queues;
  std::map<std::string, std::vector<uint8_t>> raw_latest;
  std::map<std::string, int64_t> ints;
  std::map<std::string, bool> bools;
  std::map<std::string, double> doubles;
  std::map<std::string, std::string> strings;
  std::map<std::string, std::vector<std::string>> string_arrays;
  std::vector<std::pair<std::string, double>> published_rotations;
  std::vector<std::pair<std::string, wpi::math::Pose3d>> published_poses3d;
  std::vector<std::pair<std::string, wpi::math::ChassisVelocities>>
      published_chassis_velocities;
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

  StructSubscriber(const StructSubscriber&) = delete;
  StructSubscriber& operator=(const StructSubscriber&) = delete;
  StructSubscriber(StructSubscriber&&) = default;
  StructSubscriber& operator=(StructSubscriber&&) = default;

  T Get() const {
    if (!state_) return default_val_;
    auto it = state_->raw_latest.find(name_);
    if (it == state_->raw_latest.end() ||
        it->second.size() < wpi::util::Struct<T>::GetSize()) {
      return default_val_;
    }
    return wpi::util::Struct<T>::Unpack(it->second);
  }

  std::vector<Timestamped<T>> ReadQueue() {
    std::vector<Timestamped<T>> out;
    if (!state_) return out;
    auto& q = state_->raw_queues[name_];
    for (const auto& item : q) {
      if (item.value.size() < wpi::util::Struct<T>::GetSize()) {
        continue;
      }
      out.push_back(Timestamped<T>{item.time, item.serverTime,
                                   wpi::util::Struct<T>::Unpack(item.value)});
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

  StructPublisher(const StructPublisher&) = delete;
  StructPublisher& operator=(const StructPublisher&) = delete;
  StructPublisher(StructPublisher&&) = default;
  StructPublisher& operator=(StructPublisher&&) = default;

  void Set(const T& value) {
    if (!state_) return;
    if constexpr (std::is_same_v<T, wpi::math::Rotation2d>) {
      state_->published_rotations.emplace_back(name_, value.Radians().value());
    } else if constexpr (std::is_same_v<T, wpi::math::Pose3d>) {
      state_->published_poses3d.emplace_back(name_, value);
    } else if constexpr (std::is_same_v<T, wpi::math::ChassisVelocities>) {
      state_->published_chassis_velocities.emplace_back(name_, value);
      std::vector<uint8_t> packed(wpi::util::Struct<T>::GetSize(), 0);
      wpi::util::Struct<T>::Pack(packed, value);
      state_->raw_latest[name_] = std::move(packed);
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

  StructSubscriber<T> Subscribe(T default_val, PubSubOptions options = {}) {
    state_->sub_options[name_] = options;
    return StructSubscriber<T>{state_, name_, std::move(default_val)};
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
  IntegerSubscriber(const IntegerSubscriber&) = delete;
  IntegerSubscriber& operator=(const IntegerSubscriber&) = delete;
  IntegerSubscriber(IntegerSubscriber&&) = default;
  IntegerSubscriber& operator=(IntegerSubscriber&&) = default;

  int64_t Get() const {
    if (!state_) return def_;
    auto it = state_->ints.find(name_);
    return it != state_->ints.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  int64_t def_{0};
};

class IntegerPublisher {
 public:
  IntegerPublisher() = default;
  IntegerPublisher(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  IntegerPublisher(const IntegerPublisher&) = delete;
  IntegerPublisher& operator=(const IntegerPublisher&) = delete;
  IntegerPublisher(IntegerPublisher&&) = default;
  IntegerPublisher& operator=(IntegerPublisher&&) = default;

  void Set(int64_t value) {
    if (state_) state_->ints[name_] = value;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class IntegerTopic {
 public:
  IntegerTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  IntegerSubscriber Subscribe(int64_t def) {
    return IntegerSubscriber{state_, name_, def};
  }
  IntegerPublisher Publish(const PubSubOptions& opts = {}) {
    if (state_) state_->pub_options[name_] = opts;
    return IntegerPublisher{state_, name_};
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
  BooleanSubscriber(const BooleanSubscriber&) = delete;
  BooleanSubscriber& operator=(const BooleanSubscriber&) = delete;
  BooleanSubscriber(BooleanSubscriber&&) = default;
  BooleanSubscriber& operator=(BooleanSubscriber&&) = default;

  bool Get() const {
    if (!state_) return def_;
    auto it = state_->bools.find(name_);
    return it != state_->bools.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  bool def_{false};
};

class BooleanPublisher {
 public:
  BooleanPublisher() = default;
  BooleanPublisher(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  BooleanPublisher(const BooleanPublisher&) = delete;
  BooleanPublisher& operator=(const BooleanPublisher&) = delete;
  BooleanPublisher(BooleanPublisher&&) = default;
  BooleanPublisher& operator=(BooleanPublisher&&) = default;

  void Set(bool value) {
    if (state_) state_->bools[name_] = value;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class BooleanTopic {
 public:
  BooleanTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  BooleanSubscriber Subscribe(bool def) {
    return BooleanSubscriber{state_, name_, def};
  }
  BooleanPublisher Publish(const PubSubOptions& opts = {}) {
    if (state_) state_->pub_options[name_] = opts;
    return BooleanPublisher{state_, name_};
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class DoubleSubscriber {
 public:
  DoubleSubscriber() = default;
  DoubleSubscriber(std::shared_ptr<MockNtState> state, std::string name,
                   double def)
      : state_(std::move(state)), name_(std::move(name)), def_(def) {}
  DoubleSubscriber(const DoubleSubscriber&) = delete;
  DoubleSubscriber& operator=(const DoubleSubscriber&) = delete;
  DoubleSubscriber(DoubleSubscriber&&) = default;
  DoubleSubscriber& operator=(DoubleSubscriber&&) = default;

  double Get() const {
    if (!state_) return def_;
    auto it = state_->doubles.find(name_);
    return it != state_->doubles.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  double def_{0.0};
};

class DoublePublisher {
 public:
  DoublePublisher() = default;
  DoublePublisher(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  DoublePublisher(const DoublePublisher&) = delete;
  DoublePublisher& operator=(const DoublePublisher&) = delete;
  DoublePublisher(DoublePublisher&&) = default;
  DoublePublisher& operator=(DoublePublisher&&) = default;

  void Set(double value) {
    if (state_) state_->doubles[name_] = value;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class DoubleTopic {
 public:
  DoubleTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  DoubleSubscriber Subscribe(double def) {
    return DoubleSubscriber{state_, name_, def};
  }
  DoublePublisher Publish(const PubSubOptions& opts = {}) {
    if (state_) state_->pub_options[name_] = opts;
    return DoublePublisher{state_, name_};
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
  StringSubscriber(const StringSubscriber&) = delete;
  StringSubscriber& operator=(const StringSubscriber&) = delete;
  StringSubscriber(StringSubscriber&&) = default;
  StringSubscriber& operator=(StringSubscriber&&) = default;

  std::string Get() const {
    if (!state_) return def_;
    auto it = state_->strings.find(name_);
    return it != state_->strings.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  std::string def_;
};

class StringPublisher {
 public:
  StringPublisher() = default;
  StringPublisher(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  StringPublisher(const StringPublisher&) = delete;
  StringPublisher& operator=(const StringPublisher&) = delete;
  StringPublisher(StringPublisher&&) = default;
  StringPublisher& operator=(StringPublisher&&) = default;

  void Set(std::string_view value) {
    if (state_) state_->strings[name_] = std::string(value);
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class StringTopic {
 public:
  StringTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  StringSubscriber Subscribe(std::string_view def) {
    return StringSubscriber{state_, name_, std::string(def)};
  }
  StringPublisher Publish(const PubSubOptions& opts = {}) {
    if (state_) state_->pub_options[name_] = opts;
    return StringPublisher{state_, name_};
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
};

class StringArraySubscriber {
 public:
  StringArraySubscriber() = default;
  StringArraySubscriber(std::shared_ptr<MockNtState> state, std::string name,
                        std::vector<std::string> def)
      : state_(std::move(state)),
        name_(std::move(name)),
        def_(std::move(def)) {}
  StringArraySubscriber(const StringArraySubscriber&) = delete;
  StringArraySubscriber& operator=(const StringArraySubscriber&) = delete;
  StringArraySubscriber(StringArraySubscriber&&) = default;
  StringArraySubscriber& operator=(StringArraySubscriber&&) = default;

  std::vector<std::string> Get() const {
    if (!state_) return def_;
    auto it = state_->string_arrays.find(name_);
    return it != state_->string_arrays.end() ? it->second : def_;
  }

 private:
  std::shared_ptr<MockNtState> state_;
  std::string name_;
  std::vector<std::string> def_;
};

class StringArrayTopic {
 public:
  StringArrayTopic(std::shared_ptr<MockNtState> state, std::string name)
      : state_(std::move(state)), name_(std::move(name)) {}
  StringArraySubscriber Subscribe(std::span<const std::string> def) {
    return StringArraySubscriber{state_, name_,
                                 std::vector<std::string>(def.begin(), def.end())};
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
  StructTopic<T> GetStructTopic(std::string_view name) const {
    return StructTopic<T>{state_, std::string(name)};
  }
  IntegerTopic GetIntegerTopic(std::string_view name) const {
    return IntegerTopic{state_, std::string(name)};
  }
  BooleanTopic GetBooleanTopic(std::string_view name) const {
    return BooleanTopic{state_, std::string(name)};
  }
  DoubleTopic GetDoubleTopic(std::string_view name) const {
    return DoubleTopic{state_, std::string(name)};
  }
  StringTopic GetStringTopic(std::string_view name) const {
    return StringTopic{state_, std::string(name)};
  }
  StringArrayTopic GetStringArrayTopic(std::string_view name) const {
    return StringArrayTopic{state_, std::string(name)};
  }
  void Flush() const {
    if (state_) ++state_->flush_count;
  }

  std::shared_ptr<MockNtState> state() const { return state_; }

 private:
  std::shared_ptr<MockNtState> state_;
};

}  // namespace nt
}  // namespace wpi

template <>
struct wpi::util::Struct<wpi::math::ChassisVelocities> {
  static constexpr size_t kWireBytes = sizeof(double) * 3;
  static constexpr unsigned kBitsPerByte = 8u;
  static constexpr uint8_t kByteMask = 0xFFu;

  static constexpr std::string_view GetTypeName() {
    return "ChassisVelocities";
  }
  static constexpr size_t GetSize() { return kWireBytes; }
  static constexpr std::string_view GetSchema() {
    return "double vx;double vy;double omega";
  }

  static wpi::math::ChassisVelocities Unpack(std::span<const uint8_t> data) {
    if (data.size() < kWireBytes) return {};
    auto read_f64 = [](const uint8_t* p) noexcept {
      uint64_t bits = 0;
      for (size_t i = 0; i < sizeof(bits); ++i) {
        bits |= static_cast<uint64_t>(p[i]) << (i * kBitsPerByte);
      }
      double v = 0.0;
      std::memcpy(&v, &bits, sizeof(v));
      return v;
    };
    return wpi::math::ChassisVelocities{
        wpi::units::meters_per_second_t{read_f64(data.data())},
        wpi::units::meters_per_second_t{read_f64(data.data() + sizeof(double))},
        wpi::units::radians_per_second_t{
            read_f64(data.data() + 2 * sizeof(double))},
    };
  }

  static void Pack(std::span<uint8_t> data,
                   const wpi::math::ChassisVelocities& value) {
    if (data.size() < kWireBytes) return;
    auto write_f64 = [](uint8_t* p, double v) noexcept {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      for (size_t i = 0; i < sizeof(bits); ++i) {
        p[i] = static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask);
      }
    };
    write_f64(data.data(), value.vx.value());
    write_f64(data.data() + sizeof(double), value.vy.value());
    write_f64(data.data() + 2 * sizeof(double), value.omega.value());
  }
};
