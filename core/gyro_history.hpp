#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "gpu_apriltags/pose.hpp"

namespace vision {

struct GyroYawSample {
  int64_t timestamp_ns{0};
  double yaw_rad{0.0};
  double yaw_rate_rad_s{0.0};
};

// Thread-safe timestamped robot gyro yaw history buffer supporting shortest-arc
// angle-wrap interpolation for MegaTag2-style IMU-constrained AprilTag pose
// estimation (eliminating heading-latency bias during fast robot rotation).
class GyroHistoryBuffer {
 public:
  explicit GyroHistoryBuffer(size_t capacity = 512)
      : capacity_(std::max<size_t>(2, capacity)) {
    samples_.reserve(capacity_);
  }

  void AddSample(int64_t timestamp_ns, double yaw_rad,
                 double yaw_rate_rad_s = 0.0) {
    if (!std::isfinite(yaw_rad) || !std::isfinite(yaw_rate_rad_s)) return;
    std::lock_guard lock(mutex_);
    if (!samples_.empty()) {
      if (timestamp_ns == samples_.back().timestamp_ns) {
        samples_.back() = GyroYawSample{timestamp_ns, yaw_rad, yaw_rate_rad_s};
        return;
      }
      if (timestamp_ns > samples_.back().timestamp_ns) {
        if (samples_.size() >= capacity_) {
          samples_.erase(samples_.begin());
        }
        samples_.push_back(GyroYawSample{timestamp_ns, yaw_rad, yaw_rate_rad_s});
        return;
      }
      // Out-of-order insertion: keep sorted by timestamp_ns.
      auto it = std::lower_bound(
          samples_.begin(), samples_.end(), timestamp_ns,
          [](const GyroYawSample& s, int64_t ts) { return s.timestamp_ns < ts; });
      if (it != samples_.end() && it->timestamp_ns == timestamp_ns) {
        *it = GyroYawSample{timestamp_ns, yaw_rad, yaw_rate_rad_s};
        return;
      }
      samples_.insert(it, GyroYawSample{timestamp_ns, yaw_rad, yaw_rate_rad_s});
      if (samples_.size() > capacity_) {
        samples_.erase(samples_.begin());
      }
      return;
    }
    samples_.push_back(GyroYawSample{timestamp_ns, yaw_rad, yaw_rate_rad_s});
  }

  // Interpolates robot yaw at `timestamp_ns` using shortest-arc angle wrap.
  // Returns std::nullopt if no sample exists or `timestamp_ns` is farther than
  // `max_age_ns` outside the buffered range.
  std::optional<double> InterpolateYaw(
      int64_t timestamp_ns, int64_t max_age_ns = 200'000'000LL) const {
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;

    const auto& oldest = samples_.front();
    const auto& newest = samples_.back();

    if (timestamp_ns <= oldest.timestamp_ns) {
      const int64_t diff = oldest.timestamp_ns - timestamp_ns;
      if (diff > max_age_ns) return std::nullopt;
      return WrapAngle(oldest.yaw_rad);
    }

    if (timestamp_ns >= newest.timestamp_ns) {
      const int64_t dt_ns = timestamp_ns - newest.timestamp_ns;
      if (dt_ns > max_age_ns) return std::nullopt;
      // Bounded forward extrapolation (at most 50 ms) when yaw_rate is supplied.
      const double extrap_s =
          std::min(static_cast<double>(dt_ns) * 1e-9, 0.05);
      return WrapAngle(newest.yaw_rad + newest.yaw_rate_rad_s * extrap_s);
    }

    auto upper = std::lower_bound(
        samples_.begin(), samples_.end(), timestamp_ns,
        [](const GyroYawSample& s, int64_t ts) { return s.timestamp_ns < ts; });
    if (upper == samples_.end()) return WrapAngle(newest.yaw_rad);
    if (upper->timestamp_ns == timestamp_ns || upper == samples_.begin()) {
      return WrapAngle(upper->yaw_rad);
    }
    const auto lower = upper - 1;
    const int64_t span_ns = upper->timestamp_ns - lower->timestamp_ns;
    if (span_ns <= 0) return WrapAngle(lower->yaw_rad);
    // Reject interpolation across huge gaps (> 2 * max_age_ns) where gyro stalled.
    if (span_ns > max_age_ns * 2) return std::nullopt;

    const double alpha = static_cast<double>(timestamp_ns - lower->timestamp_ns) /
                         static_cast<double>(span_ns);
    const double delta = WrapAngle(upper->yaw_rad - lower->yaw_rad);
    return WrapAngle(lower->yaw_rad + alpha * delta);
  }

  // Returns an ImuPrior constrained to planar floor + interpolated gyro heading
  // at `timestamp_ns`, or std::nullopt when stale/unavailable.
  std::optional<gpu_apriltags::ImuPrior> Interpolate(
      int64_t timestamp_ns, int64_t max_age_ns = 200'000'000LL,
      double sigma_yaw_rad = 0.02, double sigma_roll_pitch_rad = 0.02,
      double floor_z_m = 0.0, double sigma_z_m = 0.03) const {
    const auto yaw = InterpolateYaw(timestamp_ns, max_age_ns);
    if (!yaw.has_value()) return std::nullopt;
    return gpu_apriltags::ImuPrior::make_planar_floor_heading(
        *yaw, sigma_yaw_rad, sigma_roll_pitch_rad, floor_z_m, sigma_z_m);
  }

  void Clear() {
    std::lock_guard lock(mutex_);
    samples_.clear();
  }

  size_t size() const {
    std::lock_guard lock(mutex_);
    return samples_.size();
  }

  bool empty() const {
    std::lock_guard lock(mutex_);
    return samples_.empty();
  }

  std::optional<int64_t> LatestTimestampNs() const {
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;
    return samples_.back().timestamp_ns;
  }

 private:
  static double WrapAngle(double rad) noexcept {
    return std::atan2(std::sin(rad), std::cos(rad));
  }

  size_t capacity_{512};
  mutable std::mutex mutex_;
  std::vector<GyroYawSample> samples_;
};

using GyroHistory = GyroHistoryBuffer;

}  // namespace vision
