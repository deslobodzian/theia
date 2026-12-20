#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include "core/time.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {

// Default ring capacity (~5-10 s of gyro samples at 50-100 Hz robot rates).
inline constexpr size_t kDefaultGyroHistoryCapacity = 512;
// Minimum samples required to bracket an interpolation interval.
inline constexpr size_t kMinGyroHistoryCapacity = 2;
// Maximum sample staleness before rejecting gyro prior lookup (200 ms).
inline constexpr int64_t kDefaultGyroMaxAgeNs = 200LL * kNsPerMs;
// Maximum bounded forward extrapolation window when yaw rate is supplied (50 ms).
inline constexpr double kMaxGyroExtrapolationS = 0.05;
// Reject interpolation across stalled gyro gaps exceeding 2 * max_age_ns.
inline constexpr int64_t kMaxGyroGapMultiplier = 2;

// Default planar-floor IMU prior standard deviations and drift penalty.
inline constexpr double kDefaultGyroSigmaYawRad = 0.02;
inline constexpr double kDefaultGyroSigmaRollPitchRad = 0.02;
inline constexpr double kDefaultGyroFloorZM = 0.0;
inline constexpr double kDefaultGyroSigmaZM = 0.03;
inline constexpr double kDefaultGyroBaselineDriftRadS = 0.05;
// Physical upper bound on valid gyro angular rate (rad/s; ~2290 deg/s).
inline constexpr double kMaxGyroYawRateRadS = 40.0;

struct GyroYawSample {
  int64_t timestamp_ns{0};
  double yaw_rad{0.0};
  double yaw_rate_rad_s{0.0};
};

// Thread-safe timestamped robot gyro yaw history buffer supporting shortest-arc
// angle-wrap interpolation for MegaTag2-style IMU-constrained AprilTag pose
// estimation (eliminating heading-latency bias during fast robot rotation).
//
// Clock domain: all `timestamp_ns` inputs (AddSample, Interpolate,
// InterpolateYaw) MUST be in the host monotonic steady_now_ns() domain. Callers
// should query using the frame's exposure-midpoint timestamp
// (`effective_capture_ns` from `CaptureMidpoint` / `FrameResult::capture_time_ns`).
class GyroHistoryBuffer {
 public:
  explicit GyroHistoryBuffer(size_t capacity = kDefaultGyroHistoryCapacity)
      : capacity_(std::max(kMinGyroHistoryCapacity, capacity)) {
    samples_.reserve(capacity_);
  }

  void AddSample(int64_t timestamp_ns, double yaw_rad,
                 double yaw_rate_rad_s = 0.0) {
    if (!std::isfinite(yaw_rad) || !std::isfinite(yaw_rate_rad_s) ||
        std::abs(yaw_rate_rad_s) > kMaxGyroYawRateRadS) {
      return;
    }
    const double wrapped_yaw = WrapAngle(yaw_rad);
    std::lock_guard lock(mutex_);
    if (!samples_.empty()) {
      if (timestamp_ns == samples_.back().timestamp_ns) {
        samples_.back() =
            GyroYawSample{timestamp_ns, wrapped_yaw, yaw_rate_rad_s};
        return;
      }
      if (timestamp_ns > samples_.back().timestamp_ns) {
        if (samples_.size() >= capacity_) {
          samples_.erase(samples_.begin());
        }
        samples_.push_back(
            GyroYawSample{timestamp_ns, wrapped_yaw, yaw_rate_rad_s});
        return;
      }
      // Out-of-order insertion: keep sorted by timestamp_ns.
      auto it = std::lower_bound(
          samples_.begin(), samples_.end(), timestamp_ns,
          [](const GyroYawSample& s, int64_t ts) { return s.timestamp_ns < ts; });
      if (it != samples_.end() && it->timestamp_ns == timestamp_ns) {
        *it = GyroYawSample{timestamp_ns, wrapped_yaw, yaw_rate_rad_s};
        return;
      }
      samples_.insert(
          it, GyroYawSample{timestamp_ns, wrapped_yaw, yaw_rate_rad_s});
      if (samples_.size() > capacity_) {
        samples_.erase(samples_.begin());
      }
      return;
    }
    samples_.push_back(GyroYawSample{timestamp_ns, wrapped_yaw, yaw_rate_rad_s});
  }

  // Interpolates robot yaw at `timestamp_ns` using shortest-arc angle wrap.
  // Returns std::nullopt if no sample exists or `timestamp_ns` is farther than
  // `max_age_ns` outside the buffered range.
  std::optional<double> InterpolateYaw(
      int64_t timestamp_ns,
      int64_t max_age_ns = kDefaultGyroMaxAgeNs) const {
    const auto res = InterpolateWithMeta(timestamp_ns, max_age_ns);
    if (!res.has_value()) return std::nullopt;
    return res->yaw_rad;
  }

  // Returns an ImuPrior constrained to planar floor + interpolated gyro heading
  // at explicit `timestamp_ns` (host monotonic steady_now_ns() domain), scaling
  // sigma_yaw_rad proportionally with sample age/extrapolation and yaw rate, or
  // std::nullopt when stale/unavailable beyond `max_age_ns`.
  std::optional<gpu_apriltags::ImuPrior> Interpolate(
      int64_t timestamp_ns, int64_t max_age_ns = kDefaultGyroMaxAgeNs,
      double sigma_yaw_rad = kDefaultGyroSigmaYawRad,
      double sigma_roll_pitch_rad = kDefaultGyroSigmaRollPitchRad,
      double floor_z_m = kDefaultGyroFloorZM,
      double sigma_z_m = kDefaultGyroSigmaZM,
      double baseline_drift_rad_s = kDefaultGyroBaselineDriftRadS) const {
    if (!std::isfinite(sigma_yaw_rad) || !(sigma_yaw_rad > 0.0) ||
        !std::isfinite(sigma_roll_pitch_rad) || !(sigma_roll_pitch_rad > 0.0) ||
        !std::isfinite(floor_z_m) || !std::isfinite(sigma_z_m) ||
        !(sigma_z_m > 0.0) || !std::isfinite(baseline_drift_rad_s) ||
        baseline_drift_rad_s < 0.0) {
      return std::nullopt;
    }
    const auto res = InterpolateWithMeta(timestamp_ns, max_age_ns);
    if (!res.has_value()) return std::nullopt;
    const double age_penalty =
        res->age_s * (std::abs(res->yaw_rate_rad_s) + baseline_drift_rad_s);
    const double scaled_sigma = std::hypot(sigma_yaw_rad, age_penalty);
    return gpu_apriltags::ImuPrior::make_planar_floor_heading(
        res->yaw_rad, scaled_sigma, sigma_roll_pitch_rad, floor_z_m,
        sigma_z_m);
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

  std::optional<int64_t> OldestTimestampNs() const {
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;
    return samples_.front().timestamp_ns;
  }

  std::optional<int64_t> LatestTimestampNs() const {
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;
    return samples_.back().timestamp_ns;
  }

  std::vector<GyroYawSample> SnapshotSamples() const {
    std::lock_guard lock(mutex_);
    return samples_;
  }

 private:
  struct InterpolatedResult {
    double yaw_rad{0.0};
    double age_s{0.0};
    double yaw_rate_rad_s{0.0};
  };

  static uint64_t SafeDiffU64(int64_t hi, int64_t lo) noexcept {
    return static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
  }

  static uint64_t MaxGapU64(int64_t max_age_ns) noexcept {
    const uint64_t base = static_cast<uint64_t>(max_age_ns);
    constexpr uint64_t kMult = static_cast<uint64_t>(kMaxGyroGapMultiplier);
    if (base > std::numeric_limits<uint64_t>::max() / kMult) {
      return std::numeric_limits<uint64_t>::max();
    }
    return base * kMult;
  }

  std::optional<InterpolatedResult> InterpolateWithMeta(
      int64_t timestamp_ns, int64_t max_age_ns) const {
    if (max_age_ns < 0) return std::nullopt;
    const uint64_t max_age_u64 = static_cast<uint64_t>(max_age_ns);
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;

    const auto& oldest = samples_.front();
    const auto& newest = samples_.back();

    if (timestamp_ns <= oldest.timestamp_ns) {
      const uint64_t diff = SafeDiffU64(oldest.timestamp_ns, timestamp_ns);
      if (diff > max_age_u64) return std::nullopt;
      return InterpolatedResult{
          WrapAngle(oldest.yaw_rad),
          static_cast<double>(diff) * kSecondsPerNs,
          oldest.yaw_rate_rad_s,
      };
    }

    if (timestamp_ns >= newest.timestamp_ns) {
      const uint64_t dt_ns = SafeDiffU64(timestamp_ns, newest.timestamp_ns);
      if (dt_ns > max_age_u64) return std::nullopt;
      const double age_s = static_cast<double>(dt_ns) * kSecondsPerNs;
      // Bounded forward extrapolation (at most kMaxGyroExtrapolationS) when
      // yaw_rate is supplied.
      const double extrap_s = std::min(age_s, kMaxGyroExtrapolationS);
      return InterpolatedResult{
          WrapAngle(newest.yaw_rad + newest.yaw_rate_rad_s * extrap_s),
          age_s,
          newest.yaw_rate_rad_s,
      };
    }

    auto upper = std::lower_bound(
        samples_.begin(), samples_.end(), timestamp_ns,
        [](const GyroYawSample& s, int64_t ts) { return s.timestamp_ns < ts; });
    if (upper == samples_.end()) {
      return InterpolatedResult{WrapAngle(newest.yaw_rad), 0.0,
                                newest.yaw_rate_rad_s};
    }
    if (upper->timestamp_ns == timestamp_ns || upper == samples_.begin()) {
      return InterpolatedResult{WrapAngle(upper->yaw_rad), 0.0,
                                upper->yaw_rate_rad_s};
    }
    const auto lower = upper - 1;
    if (upper->timestamp_ns <= lower->timestamp_ns) {
      return InterpolatedResult{WrapAngle(lower->yaw_rad), 0.0,
                                lower->yaw_rate_rad_s};
    }
    const uint64_t span_ns =
        SafeDiffU64(upper->timestamp_ns, lower->timestamp_ns);
    // Reject interpolation across huge gaps (> kMaxGyroGapMultiplier * max_age_ns)
    // where gyro stalled.
    if (span_ns > MaxGapU64(max_age_ns)) return std::nullopt;

    const uint64_t dt_lo = SafeDiffU64(timestamp_ns, lower->timestamp_ns);
    const uint64_t dt_hi = SafeDiffU64(upper->timestamp_ns, timestamp_ns);
    const double alpha =
        static_cast<double>(dt_lo) / static_cast<double>(span_ns);
    const double delta = WrapAngle(upper->yaw_rad - lower->yaw_rad);
    const uint64_t nearest_ns = std::min(dt_lo, dt_hi);
    const double interp_rate =
        (1.0 - alpha) * lower->yaw_rate_rad_s + alpha * upper->yaw_rate_rad_s;
    const double span_rate =
        std::abs(delta) / (static_cast<double>(span_ns) * kSecondsPerNs);
    const double eff_rate =
        std::max(std::abs(interp_rate), span_rate);
    return InterpolatedResult{
        WrapAngle(lower->yaw_rad + alpha * delta),
        static_cast<double>(nearest_ns) * kSecondsPerNs,
        eff_rate,
    };
  }

  static double WrapAngle(double rad) noexcept {
    return std::atan2(std::sin(rad), std::cos(rad));
  }

  size_t capacity_{kDefaultGyroHistoryCapacity};
  mutable std::mutex mutex_;
  std::vector<GyroYawSample> samples_;
};

using GyroHistory = GyroHistoryBuffer;

}  // namespace vision
