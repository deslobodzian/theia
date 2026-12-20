#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include "core/field_layout.hpp"
#include "core/time.hpp"

namespace vision {

// Default ring capacity (~5-10 s of simulated robot poses at 50-100 Hz).
inline constexpr size_t kDefaultSimPoseHistoryCapacity = 512;
// Minimum samples required to bracket an interpolation interval.
inline constexpr size_t kMinSimPoseHistoryCapacity = 2;
// Maximum sample staleness before falling back from external sim pose (500 ms).
inline constexpr int64_t kDefaultSimPoseMaxAgeNs = 500LL * kNsPerMs;
// Reject interpolation across stalled sim pose gaps exceeding 2 * max_age_ns.
inline constexpr int64_t kMaxSimPoseGapMultiplier = 2;
// Bounded short forward extrapolation window (40 ms) to bridge 50 Hz WPILib
// sim ticks when synthetic cameras render at 60-120 Hz.
inline constexpr double kMaxSimPoseExtrapolationS = 0.04;
// Valid finite-difference span bounds for velocity-based forward extrapolation.
inline constexpr int64_t kMinSimPoseExtrapSpanNs = 1LL * kNsPerMs;
inline constexpr int64_t kMaxSimPoseExtrapSpanNs = 150LL * kNsPerMs;
// Velocity caps above which consecutive pose jumps are treated as teleports
// (e.g., ResetPose) and held without extrapolation overshoot.
inline constexpr double kMaxSimPoseExtrapLinearSpeedMps = 10.0;
inline constexpr double kMaxSimPoseExtrapAngularSpeedRadS = 20.0;
// Minimum squared quaternion norm below which orientation is degenerate.
inline constexpr double kMinSimPoseQuaternionNormSq = 1e-12;
// Dot-product threshold above which SLERP falls back to normalized lerp to
// avoid dividing by sin(theta) near zero.
inline constexpr double kSlerpDotLinearThreshold = 0.999999;
// Minimum rotation axis norm below which delta rotation is treated as identity.
inline constexpr double kMinSimPoseAxisNorm = 1e-12;

struct SimPoseSample {
  int64_t timestamp_ns{0};
  Pose3d pose{};
};

// Returns true iff all 7 Pose3d coordinates are finite and quaternion norm is
// non-degenerate.
inline bool IsValidPose3d(const Pose3d& pose) noexcept {
  if (!std::isfinite(pose.x_m) || !std::isfinite(pose.y_m) ||
      !std::isfinite(pose.z_m) || !std::isfinite(pose.qw) ||
      !std::isfinite(pose.qx) || !std::isfinite(pose.qy) ||
      !std::isfinite(pose.qz)) {
    return false;
  }
  const double norm_sq = pose.qw * pose.qw + pose.qx * pose.qx +
                         pose.qy * pose.qy + pose.qz * pose.qz;
  return std::isfinite(norm_sq) && norm_sq >= kMinSimPoseQuaternionNormSq;
}

// Thread-safe timestamped 3D robot pose history buffer supporting smooth SE(3)
// interpolation (linear translation + shortest-arc quaternion SLERP) and
// bounded short forward extrapolation for closed-loop FRC desktop simulation.
//
// Clock domain: all `timestamp_ns` inputs MUST be in host monotonic
// `vision::steady_now_ns()` nanoseconds.
class PoseHistoryBuffer {
 public:
  explicit PoseHistoryBuffer(size_t capacity = kDefaultSimPoseHistoryCapacity)
      : capacity_(std::max(kMinSimPoseHistoryCapacity, capacity)) {
    samples_.reserve(capacity_);
  }

  // Validates, normalizes quaternion, and stores a timestamped pose sample.
  // Returns false (fail-closed) if the pose has non-finite values or a
  // degenerate quaternion.
  bool AddSample(int64_t timestamp_ns, const Pose3d& pose) {
    if (!IsValidPose3d(pose)) return false;
    const Pose3d normalized = NormalizeQuaternion(pose);

    std::lock_guard lock(mutex_);
    if (!samples_.empty()) {
      if (timestamp_ns == samples_.back().timestamp_ns) {
        samples_.back() = SimPoseSample{timestamp_ns, normalized};
        return true;
      }
      if (timestamp_ns > samples_.back().timestamp_ns) {
        if (samples_.size() >= capacity_) {
          samples_.erase(samples_.begin());
        }
        samples_.push_back(SimPoseSample{timestamp_ns, normalized});
        return true;
      }
      auto it = std::lower_bound(
          samples_.begin(), samples_.end(), timestamp_ns,
          [](const SimPoseSample& s, int64_t ts) {
            return s.timestamp_ns < ts;
          });
      if (it != samples_.end() && it->timestamp_ns == timestamp_ns) {
        *it = SimPoseSample{timestamp_ns, normalized};
        return true;
      }
      samples_.insert(it, SimPoseSample{timestamp_ns, normalized});
      if (samples_.size() > capacity_) {
        samples_.erase(samples_.begin());
      }
      return true;
    }
    samples_.push_back(SimPoseSample{timestamp_ns, normalized});
    return true;
  }

  // Interpolates (or boundedly extrapolates) the robot pose at `timestamp_ns`.
  // Returns std::nullopt if the buffer is empty, `max_age_ns < 0`, the query is
  // outside `[oldest - max_age_ns, newest + max_age_ns]`, or the bracketing
  // samples span a stalled gap larger than `2 * max_age_ns`.
  std::optional<Pose3d> Interpolate(
      int64_t timestamp_ns,
      int64_t max_age_ns = kDefaultSimPoseMaxAgeNs) const {
    if (max_age_ns < 0) return std::nullopt;
    const uint64_t max_age_u64 = static_cast<uint64_t>(max_age_ns);
    std::lock_guard lock(mutex_);
    if (samples_.empty()) return std::nullopt;

    const auto& oldest = samples_.front();
    const auto& newest = samples_.back();

    if (timestamp_ns <= oldest.timestamp_ns) {
      if (SafeDiffU64(oldest.timestamp_ns, timestamp_ns) > max_age_u64) {
        return std::nullopt;
      }
      return oldest.pose;
    }

    if (timestamp_ns >= newest.timestamp_ns) {
      const uint64_t dt_ns = SafeDiffU64(timestamp_ns, newest.timestamp_ns);
      if (dt_ns > max_age_u64) return std::nullopt;
      if (dt_ns == 0 || samples_.size() < kMinSimPoseHistoryCapacity) {
        return newest.pose;
      }
      const auto& prev = samples_[samples_.size() - 2];
      return ExtrapolateBounded(prev, newest, dt_ns);
    }

    auto upper = std::lower_bound(
        samples_.begin(), samples_.end(), timestamp_ns,
        [](const SimPoseSample& s, int64_t ts) { return s.timestamp_ns < ts; });
    if (upper == samples_.end()) return newest.pose;
    if (upper->timestamp_ns == timestamp_ns || upper == samples_.begin()) {
      return upper->pose;
    }

    const auto lower = upper - 1;
    if (upper->timestamp_ns <= lower->timestamp_ns) return lower->pose;
    const uint64_t span_ns =
        SafeDiffU64(upper->timestamp_ns, lower->timestamp_ns);
    if (span_ns > MaxGapU64(max_age_ns)) return std::nullopt;

    const double alpha =
        static_cast<double>(SafeDiffU64(timestamp_ns, lower->timestamp_ns)) /
        static_cast<double>(span_ns);
    return InterpolatePose3d(lower->pose, upper->pose, alpha);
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
  static Pose3d NormalizeQuaternion(Pose3d p) noexcept {
    const double inv_norm =
        1.0 / std::sqrt(p.qw * p.qw + p.qx * p.qx + p.qy * p.qy + p.qz * p.qz);
    p.qw *= inv_norm;
    p.qx *= inv_norm;
    p.qy *= inv_norm;
    p.qz *= inv_norm;
    return p;
  }

  static std::array<double, 4> QuatMul(const std::array<double, 4>& a,
                                       const std::array<double, 4>& b) noexcept {
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
  }

  static Pose3d InterpolatePose3d(const Pose3d& a, const Pose3d& b,
                                  double alpha) noexcept {
    const double one_minus_a = 1.0 - alpha;
    Pose3d out;
    out.x_m = one_minus_a * a.x_m + alpha * b.x_m;
    out.y_m = one_minus_a * a.y_m + alpha * b.y_m;
    out.z_m = one_minus_a * a.z_m + alpha * b.z_m;

    double bw = b.qw;
    double bx = b.qx;
    double by = b.qy;
    double bz = b.qz;
    double dot = a.qw * bw + a.qx * bx + a.qy * by + a.qz * bz;
    if (dot < 0.0) {
      // Shortest-arc quaternion hemisphere flip.
      dot = -dot;
      bw = -bw;
      bx = -bx;
      by = -by;
      bz = -bz;
    }
    dot = std::clamp(dot, 0.0, 1.0);

    double wa = one_minus_a;
    double wb = alpha;
    if (dot < kSlerpDotLinearThreshold) {
      const double theta = std::acos(dot);
      const double sin_theta = std::sin(theta);
      if (sin_theta > kMinSimPoseAxisNorm) {
        wa = std::sin(one_minus_a * theta) / sin_theta;
        wb = std::sin(alpha * theta) / sin_theta;
      }
    }

    out.qw = wa * a.qw + wb * bw;
    out.qx = wa * a.qx + wb * bx;
    out.qy = wa * a.qy + wb * by;
    out.qz = wa * a.qz + wb * bz;
    return NormalizeQuaternion(out);
  }

  static uint64_t SafeDiffU64(int64_t hi, int64_t lo) noexcept {
    return static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
  }

  static uint64_t MaxGapU64(int64_t max_age_ns) noexcept {
    const uint64_t base = static_cast<uint64_t>(max_age_ns);
    constexpr uint64_t kMult = static_cast<uint64_t>(kMaxSimPoseGapMultiplier);
    if (base > std::numeric_limits<uint64_t>::max() / kMult) {
      return std::numeric_limits<uint64_t>::max();
    }
    return base * kMult;
  }

  static Pose3d ExtrapolateBounded(const SimPoseSample& prev,
                                   const SimPoseSample& curr,
                                   uint64_t dt_ns) noexcept {
    if (curr.timestamp_ns <= prev.timestamp_ns) return curr.pose;
    const uint64_t span_ns = SafeDiffU64(curr.timestamp_ns, prev.timestamp_ns);
    if (span_ns < static_cast<uint64_t>(kMinSimPoseExtrapSpanNs) ||
        span_ns > static_cast<uint64_t>(kMaxSimPoseExtrapSpanNs)) {
      return curr.pose;
    }

    const double span_s = static_cast<double>(span_ns) * kSecondsPerNs;
    const double dx = curr.pose.x_m - prev.pose.x_m;
    const double dy = curr.pose.y_m - prev.pose.y_m;
    const double dz = curr.pose.z_m - prev.pose.z_m;
    const double linear_speed_mps = std::hypot(dx, dy, dz) / span_s;

    // Relative rotation q_rel = conj(q_prev) * q_curr.
    const std::array<double, 4> q_prev_conj{prev.pose.qw, -prev.pose.qx,
                                            -prev.pose.qy, -prev.pose.qz};
    const std::array<double, 4> q_curr{curr.pose.qw, curr.pose.qx, curr.pose.qy,
                                       curr.pose.qz};
    auto q_rel = QuatMul(q_prev_conj, q_curr);
    if (q_rel[0] < 0.0) {
      for (double& c : q_rel) c = -c;
    }
    const double vec_norm = std::hypot(q_rel[1], q_rel[2], q_rel[3]);
    const double dtheta_rad = 2.0 * std::atan2(vec_norm, q_rel[0]);
    const double angular_speed_rad_s = dtheta_rad / span_s;

    if (linear_speed_mps > kMaxSimPoseExtrapLinearSpeedMps ||
        angular_speed_rad_s > kMaxSimPoseExtrapAngularSpeedRadS) {
      // Likely a ResetPose / teleport — hold newest pose without overshoot.
      return curr.pose;
    }

    const double extrap_s = std::min(static_cast<double>(dt_ns) * kSecondsPerNs,
                                     kMaxSimPoseExtrapolationS);
    const double scale = extrap_s / span_s;

    Pose3d out = curr.pose;
    out.x_m += dx * scale;
    out.y_m += dy * scale;
    out.z_m += dz * scale;

    if (vec_norm > kMinSimPoseAxisNorm && dtheta_rad > 0.0) {
      const double half_angle = 0.5 * dtheta_rad * scale;
      const double s = std::sin(half_angle) / vec_norm;
      const std::array<double, 4> q_delta{std::cos(half_angle), q_rel[1] * s,
                                          q_rel[2] * s, q_rel[3] * s};
      const auto q_out = QuatMul(q_curr, q_delta);
      out.qw = q_out[0];
      out.qx = q_out[1];
      out.qy = q_out[2];
      out.qz = q_out[3];
      out = NormalizeQuaternion(out);
    }
    return out;
  }

  size_t capacity_{kDefaultSimPoseHistoryCapacity};
  mutable std::mutex mutex_;
  std::vector<SimPoseSample> samples_;
};

}  // namespace vision
