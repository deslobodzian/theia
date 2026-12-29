#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include "core/time.hpp"

namespace vision {

// Default ring capacity (~5-10 s of chassis velocity samples at 50-100 Hz).
inline constexpr size_t kDefaultChassisVelCapacity = 512u;
// Minimum samples required to bracket an interpolation interval.
inline constexpr size_t kMinChassisVelCapacity = 2u;
// Maximum sample staleness / gap age before rejecting lookups (200 ms).
inline constexpr int64_t kDefaultChassisVelMaxAgeNs = 200LL * kNsPerMs;
// Maximum bounded edge extrapolation beyond oldest/newest sample (50 ms).
inline constexpr double kMaxChassisVelExtrapolationS = 0.05;
// Reject interpolation/integration across stalled gaps > 2 * max_age_ns.
inline constexpr int64_t kMaxChassisVelGapMultiplier = 2;
// Fail-closed physical sanity bounds for FRC robot chassis speeds.
inline constexpr double kMaxChassisVelLinearMps = 20.0;
inline constexpr double kMaxChassisVelOmegaRadS = 40.0;
// Small-angle threshold (rad) for exact SE(2) exponential Taylor expansion.
inline constexpr double kChassisVelSmallYawRad = 1e-7;

// Robot-frame chassis velocity sample (WPILib NWU: +X forward, +Y left, +Z CCW).
struct ChassisVelocitySample {
  int64_t timestamp_ns{0};
  double vx_mps{0.0};
  double vy_mps{0.0};
  double omega_rad_s{0.0};
};

// Integrated planar SE(2) robot displacement from `from_ns` to `to_ns`,
// expressed in the robot body frame at `from_ns`:
//   T_robot_from_to = { Rz(dyaw_rad), [dx_m, dy_m, 0]^T }.
struct ChassisDisplacement2d {
  double dx_m{0.0};
  double dy_m{0.0};
  double dyaw_rad{0.0};
};

// Thread-safe timestamped robot chassis velocity ring buffer supporting
// piecewise-linear interpolation and exact midpoint SE(2) displacement
// integration for multi-camera shutter-skew compensation.
//
// Clock domain: all `timestamp_ns`, `from_ns`, and `to_ns` values MUST be in
// the host monotonic `steady_now_ns()` domain.
class ChassisVelocityHistoryBuffer {
 public:
  explicit ChassisVelocityHistoryBuffer(
      size_t capacity = kDefaultChassisVelCapacity)
      : capacity_(std::max(kMinChassisVelCapacity, capacity)) {
    samples_.reserve(capacity_);
  }

  // Adds a robot-frame velocity sample. Fails closed (returns false) on
  // non-finite or physically absurd speeds.
  bool AddSample(int64_t timestamp_ns, double vx_mps, double vy_mps,
                 double omega_rad_s) {
    if (!std::isfinite(vx_mps) || !std::isfinite(vy_mps) ||
        !std::isfinite(omega_rad_s)) {
      return false;
    }
    if (std::abs(vx_mps) > kMaxChassisVelLinearMps ||
        std::abs(vy_mps) > kMaxChassisVelLinearMps ||
        std::abs(omega_rad_s) > kMaxChassisVelOmegaRadS) {
      return false;
    }
    std::lock_guard lock(mutex_);
    const ChassisVelocitySample sample{timestamp_ns, vx_mps, vy_mps,
                                       omega_rad_s};
    if (!samples_.empty()) {
      if (timestamp_ns == samples_.back().timestamp_ns) {
        samples_.back() = sample;
        return true;
      }
      if (timestamp_ns > samples_.back().timestamp_ns) {
        if (samples_.size() >= capacity_) {
          samples_.erase(samples_.begin());
        }
        samples_.push_back(sample);
        return true;
      }
      // Out-of-order insertion: keep sorted by timestamp_ns.
      auto it = std::lower_bound(
          samples_.begin(), samples_.end(), timestamp_ns,
          [](const ChassisVelocitySample& s, int64_t ts) {
            return s.timestamp_ns < ts;
          });
      if (it != samples_.end() && it->timestamp_ns == timestamp_ns) {
        *it = sample;
        return true;
      }
      samples_.insert(it, sample);
      if (samples_.size() > capacity_) {
        samples_.erase(samples_.begin());
      }
      return true;
    }
    samples_.push_back(sample);
    return true;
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

  std::vector<ChassisVelocitySample> SnapshotSamples() const {
    std::lock_guard lock(mutex_);
    return samples_;
  }

  // Returns linearly interpolated robot-frame velocity at `timestamp_ns`,
  // allowing constant-velocity edge hold up to
  // min(max_age_ns, kMaxChassisVelExtrapolationS), or std::nullopt when stale
  // or spanning a stalled sample gap > 2 * max_age_ns.
  std::optional<ChassisVelocitySample> Interpolate(
      int64_t timestamp_ns,
      int64_t max_age_ns = kDefaultChassisVelMaxAgeNs) const {
    if (max_age_ns < 0) return std::nullopt;
    std::lock_guard lock(mutex_);
    return InterpolateLocked(timestamp_ns, max_age_ns);
  }

  // Integrates robot SE(2) displacement from `from_ns` to `to_ns` expressed in
  // the `from_ns` robot body frame via exact piecewise-linear midpoint SE(2)
  // exponential steps over all buffered sample knots in between. Supports both
  // forward (to_ns >= from_ns) and backward (to_ns < from_ns) integration.
  std::optional<ChassisDisplacement2d> IntegrateDisplacement(
      int64_t from_ns, int64_t to_ns,
      int64_t max_age_ns = kDefaultChassisVelMaxAgeNs) const {
    if (max_age_ns < 0) return std::nullopt;
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;

    const auto start_vel = InterpolateLocked(from_ns, max_age_ns);
    if (!start_vel.has_value()) return std::nullopt;
    if (from_ns == to_ns) {
      return ChassisDisplacement2d{0.0, 0.0, 0.0};
    }
    const auto end_vel = InterpolateLocked(to_ns, max_age_ns);
    if (!end_vel.has_value()) return std::nullopt;

    const int64_t lo_ns = std::min(from_ns, to_ns);
    const int64_t hi_ns = std::max(from_ns, to_ns);
    const uint64_t max_gap_u64 = MaxGapU64(max_age_ns);

    // Collect strictly interior buffered sample knots in (lo_ns, hi_ns) and
    // verify no internal gap exceeds max_gap_u64.
    auto first_it = std::upper_bound(
        samples_.begin(), samples_.end(), lo_ns,
        [](int64_t ts, const ChassisVelocitySample& s) {
          return ts < s.timestamp_ns;
        });
    auto end_it = std::lower_bound(
        first_it, samples_.end(), hi_ns,
        [](const ChassisVelocitySample& s, int64_t ts) {
          return s.timestamp_ns < ts;
        });

    if (first_it != end_it) {
      if (first_it != samples_.begin()) {
        const auto prev_it = first_it - 1;
        if (SafeDiffU64(first_it->timestamp_ns, prev_it->timestamp_ns) >
            max_gap_u64) {
          return std::nullopt;
        }
      }
      for (auto it = first_it; std::next(it) != end_it; ++it) {
        if (SafeDiffU64(std::next(it)->timestamp_ns, it->timestamp_ns) >
            max_gap_u64) {
          return std::nullopt;
        }
      }
      if (end_it != samples_.end()) {
        const auto last_interior = end_it - 1;
        if (SafeDiffU64(end_it->timestamp_ns, last_interior->timestamp_ns) >
            max_gap_u64) {
          return std::nullopt;
        }
      }
    } else if (first_it != samples_.begin() && first_it != samples_.end()) {
      const auto prev_it = first_it - 1;
      if (SafeDiffU64(first_it->timestamp_ns, prev_it->timestamp_ns) >
          max_gap_u64) {
        return std::nullopt;
      }
    }

    double x_m = 0.0;
    double y_m = 0.0;
    double yaw_rad = 0.0;

    auto step_se2 = [&](const ChassisVelocitySample& a,
                        const ChassisVelocitySample& b) {
      const double dt_s =
          ((b.timestamp_ns >= a.timestamp_ns)
               ? static_cast<double>(static_cast<uint64_t>(b.timestamp_ns) -
                                     static_cast<uint64_t>(a.timestamp_ns))
               : -static_cast<double>(static_cast<uint64_t>(a.timestamp_ns) -
                                      static_cast<uint64_t>(b.timestamp_ns))) *
          kSecondsPerNs;
      if (dt_s == 0.0) return;
      const double vx_mid = 0.5 * (a.vx_mps + b.vx_mps);
      const double vy_mid = 0.5 * (a.vy_mps + b.vy_mps);
      const double w_mid = 0.5 * (a.omega_rad_s + b.omega_rad_s);
      const double dtheta = w_mid * dt_s;

      double s_coeff = 1.0;
      double c_coeff = 0.0;
      if (std::abs(dtheta) < kChassisVelSmallYawRad) {
        const double d2 = dtheta * dtheta;
        s_coeff = 1.0 - d2 / 6.0;
        c_coeff = 0.5 * dtheta - (dtheta * d2) / 24.0;
      } else {
        s_coeff = std::sin(dtheta) / dtheta;
        c_coeff = (1.0 - std::cos(dtheta)) / dtheta;
      }

      const double dx_local = dt_s * (s_coeff * vx_mid - c_coeff * vy_mid);
      const double dy_local = dt_s * (c_coeff * vx_mid + s_coeff * vy_mid);

      const double cy = std::cos(yaw_rad);
      const double sy = std::sin(yaw_rad);
      x_m += cy * dx_local - sy * dy_local;
      y_m += sy * dx_local + cy * dy_local;
      yaw_rad += dtheta;
    };

    ChassisVelocitySample prev = *start_vel;
    if (from_ns < to_ns) {
      for (auto it = first_it; it != end_it; ++it) {
        step_se2(prev, *it);
        prev = *it;
      }
    } else {
      for (auto it = end_it; it != first_it;) {
        --it;
        step_se2(prev, *it);
        prev = *it;
      }
    }
    step_se2(prev, *end_vel);

    if (!std::isfinite(x_m) || !std::isfinite(y_m) || !std::isfinite(yaw_rad)) {
      return std::nullopt;
    }
    return ChassisDisplacement2d{x_m, y_m, yaw_rad};
  }

 private:
  static uint64_t SafeDiffU64(int64_t hi, int64_t lo) noexcept {
    return static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
  }

  static uint64_t MaxEdgeExtrapU64(int64_t max_age_ns) noexcept {
    const uint64_t kMaxExtrapNs = static_cast<uint64_t>(
        std::llround(kMaxChassisVelExtrapolationS * static_cast<double>(kNsPerS)));
    return std::min(static_cast<uint64_t>(max_age_ns), kMaxExtrapNs);
  }

  static uint64_t MaxGapU64(int64_t max_age_ns) noexcept {
    const uint64_t base = static_cast<uint64_t>(max_age_ns);
    constexpr uint64_t kMult =
        static_cast<uint64_t>(kMaxChassisVelGapMultiplier);
    if (base > std::numeric_limits<uint64_t>::max() / kMult) {
      return std::numeric_limits<uint64_t>::max();
    }
    return base * kMult;
  }

  std::optional<ChassisVelocitySample> InterpolateLocked(
      int64_t timestamp_ns, int64_t max_age_ns) const {
    if (samples_.empty()) return std::nullopt;

    const auto& oldest = samples_.front();
    const auto& newest = samples_.back();
    const uint64_t max_edge_ns = MaxEdgeExtrapU64(max_age_ns);

    if (timestamp_ns <= oldest.timestamp_ns) {
      if (SafeDiffU64(oldest.timestamp_ns, timestamp_ns) > max_edge_ns) {
        return std::nullopt;
      }
      return ChassisVelocitySample{timestamp_ns, oldest.vx_mps, oldest.vy_mps,
                                   oldest.omega_rad_s};
    }

    if (timestamp_ns >= newest.timestamp_ns) {
      if (SafeDiffU64(timestamp_ns, newest.timestamp_ns) > max_edge_ns) {
        return std::nullopt;
      }
      return ChassisVelocitySample{timestamp_ns, newest.vx_mps, newest.vy_mps,
                                   newest.omega_rad_s};
    }

    auto upper = std::lower_bound(
        samples_.begin(), samples_.end(), timestamp_ns,
        [](const ChassisVelocitySample& s, int64_t ts) {
          return s.timestamp_ns < ts;
        });
    if (upper == samples_.end()) {
      return ChassisVelocitySample{timestamp_ns, newest.vx_mps, newest.vy_mps,
                                   newest.omega_rad_s};
    }
    if (upper->timestamp_ns == timestamp_ns || upper == samples_.begin()) {
      return ChassisVelocitySample{timestamp_ns, upper->vx_mps, upper->vy_mps,
                                   upper->omega_rad_s};
    }

    const auto lower = upper - 1;
    if (upper->timestamp_ns <= lower->timestamp_ns) {
      return ChassisVelocitySample{timestamp_ns, lower->vx_mps, lower->vy_mps,
                                   lower->omega_rad_s};
    }
    const uint64_t span_ns =
        SafeDiffU64(upper->timestamp_ns, lower->timestamp_ns);
    if (span_ns > MaxGapU64(max_age_ns)) {
      return std::nullopt;
    }

    const double alpha =
        static_cast<double>(SafeDiffU64(timestamp_ns, lower->timestamp_ns)) /
        static_cast<double>(span_ns);
    const double vx =
        (1.0 - alpha) * lower->vx_mps + alpha * upper->vx_mps;
    const double vy =
        (1.0 - alpha) * lower->vy_mps + alpha * upper->vy_mps;
    const double omega =
        (1.0 - alpha) * lower->omega_rad_s + alpha * upper->omega_rad_s;
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(omega)) {
      return std::nullopt;
    }
    return ChassisVelocitySample{timestamp_ns, vx, vy, omega};
  }

  size_t capacity_{kDefaultChassisVelCapacity};
  mutable std::mutex mutex_;
  std::vector<ChassisVelocitySample> samples_;
};

}  // namespace vision
