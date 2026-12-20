#include "server/camera_quarantine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/time.hpp"

namespace vision::server {
namespace {

constexpr size_t kMinClusterCameras = 3u;
constexpr size_t kTwoCameraCount = 2u;
constexpr int kMinConsensusCliqueSize = 2;
constexpr size_t kMaxBitmaskCameras = 64u;
constexpr size_t kMaxEnumeratedCliques = 256u;

double WrapAngleRad(double rad) noexcept {
  if (!std::isfinite(rad)) return 0.0;
  return std::atan2(std::sin(rad), std::cos(rad));
}

bool IsFinitePose2d(const Pose2d& p) noexcept {
  return std::isfinite(p.x_m) && std::isfinite(p.y_m) &&
         std::isfinite(p.yaw_rad);
}

double PoseDistM(const Pose2d& a, const Pose2d& b) noexcept {
  return std::hypot(a.x_m - b.x_m, a.y_m - b.y_m);
}

double PoseYawDiffDeg(const Pose2d& a, const Pose2d& b) noexcept {
  return std::abs(WrapAngleRad(a.yaw_rad - b.yaw_rad)) * vision::kRadToDeg;
}

void EnumerateMaximalCliques(uint64_t r, uint64_t p, uint64_t x,
                             const std::vector<uint64_t>& adj,
                             std::vector<uint64_t>& out_cliques) {
  if (out_cliques.size() >= kMaxEnumeratedCliques) return;
  if (p == 0u && x == 0u) {
    out_cliques.push_back(r);
    return;
  }
  const uint64_t px = p | x;
  int pivot = 0;
  int best_deg = -1;
  uint64_t scan = px;
  while (scan != 0u) {
    const int u = std::countr_zero(scan);
    scan &= (scan - 1u);
    const int deg = std::popcount(p & adj[static_cast<size_t>(u)]);
    if (deg > best_deg) {
      best_deg = deg;
      pivot = u;
    }
  }
  uint64_t candidates = p & ~adj[static_cast<size_t>(pivot)];
  while (candidates != 0u && out_cliques.size() < kMaxEnumeratedCliques) {
    const int v = std::countr_zero(candidates);
    const uint64_t v_bit = uint64_t{1} << v;
    candidates &= ~v_bit;
    EnumerateMaximalCliques(r | v_bit, p & adj[static_cast<size_t>(v)],
                            x & adj[static_cast<size_t>(v)], adj, out_cliques);
    p &= ~v_bit;
    x |= v_bit;
  }
}

void ResetGoodCamera(CameraQuarantineState& st, uint64_t seq) noexcept {
  if (st.quarantined) return;
  if (seq > 0 && seq == st.last_evaluated_seq) return;
  if (seq > 0) st.last_evaluated_seq = seq;
  st.consecutive_bad_frames = 0;
}

bool RecordBadCamera(CameraQuarantineState& st, uint64_t seq, double dist_m,
                     double diff_deg) {
  if (st.quarantined) return false;
  if (seq > 0 && seq == st.last_evaluated_seq) return false;
  if (seq > 0) st.last_evaluated_seq = seq;

  if (!st.has_ewma) {
    st.ewma_residual_m = dist_m;
    st.ewma_residual_deg = diff_deg;
    st.has_ewma = true;
  } else {
    st.ewma_residual_m = kQuarantineEwmaAlpha * dist_m +
                         (1.0 - kQuarantineEwmaAlpha) * st.ewma_residual_m;
    st.ewma_residual_deg = kQuarantineEwmaAlpha * diff_deg +
                           (1.0 - kQuarantineEwmaAlpha) * st.ewma_residual_deg;
  }
  st.consecutive_bad_frames += 1u;
  if (st.consecutive_bad_frames >= kQuarantineMinConsecutiveFrames) {
    st.quarantined = true;
    st.reason = "sustained_pose_bias";
    return true;
  }
  return false;
}

}  // namespace

std::vector<std::string> CameraQuarantineMonitor::Update(
    const std::vector<QuarantineCameraSample>& samples,
    std::optional<double> aligned_gyro_yaw_rad, double cluster_threshold_m,
    double cluster_threshold_deg) {
  std::vector<std::string> newly_quarantined;

  std::vector<const QuarantineCameraSample*> active;
  active.reserve(samples.size());
  std::unordered_set<std::string> seen_keys;
  seen_keys.reserve(samples.size());
  for (const auto& s : samples) {
    if (s.stable_key.empty() || !s.valid || !IsFinitePose2d(s.pose_2d)) {
      continue;
    }
    if (IsQuarantined(s.stable_key)) continue;
    if (!seen_keys.insert(s.stable_key).second) continue;
    active.push_back(&s);
  }

  const size_t n = active.size();
  if (n < kTwoCameraCount) {
    return newly_quarantined;
  }

  // Fail closed when multiple cameras have uncompensated capture timestamps
  // spread wider than kQuarantineMaxUncompensatedSpreadMs so normal robot
  // motion across staggered camera phases never latches a false quarantine.
  bool any_uncompensated = false;
  int64_t min_cap_ns = 0;
  int64_t max_cap_ns = 0;
  for (const auto* s : active) {
    if (!s->motion_compensated) any_uncompensated = true;
    if (s->capture_time_ns > 0) {
      if (min_cap_ns == 0 || s->capture_time_ns < min_cap_ns) {
        min_cap_ns = s->capture_time_ns;
      }
      if (s->capture_time_ns > max_cap_ns) {
        max_cap_ns = s->capture_time_ns;
      }
    }
  }
  if (any_uncompensated && min_cap_ns > 0 && max_cap_ns > min_cap_ns) {
    const double spread_ms =
        static_cast<double>(max_cap_ns - min_cap_ns) * vision::kMsPerNs;
    if (spread_ms > kQuarantineMaxUncompensatedSpreadMs) {
      return newly_quarantined;
    }
  }

  if (n == kTwoCameraCount) {
    const auto* a = active[0];
    const auto* b = active[1];
    const double dist_m = PoseDistM(a->pose_2d, b->pose_2d);
    const double diff_deg = PoseYawDiffDeg(a->pose_2d, b->pose_2d);
    if (dist_m <= kQuarantineResidualThresholdM &&
        diff_deg <= kQuarantineResidualThresholdDeg) {
      ResetGoodCamera(states_[a->stable_key], a->sequence_number);
      ResetGoodCamera(states_[b->stable_key], b->sequence_number);
      return newly_quarantined;
    }

    // Without a field-aligned gyro tie-breaker, never guess which of two
    // disagreeing cameras is bumped. Prefer each camera's own timestamp-aligned
    // gyro yaw to avoid rotational lag error between staggered frames.
    const std::optional<double> gyro_a =
        (a->aligned_gyro_yaw_rad.has_value() &&
         std::isfinite(*a->aligned_gyro_yaw_rad))
            ? a->aligned_gyro_yaw_rad
            : ((aligned_gyro_yaw_rad.has_value() &&
                std::isfinite(*aligned_gyro_yaw_rad))
                   ? aligned_gyro_yaw_rad
                   : std::nullopt);
    const std::optional<double> gyro_b =
        (b->aligned_gyro_yaw_rad.has_value() &&
         std::isfinite(*b->aligned_gyro_yaw_rad))
            ? b->aligned_gyro_yaw_rad
            : ((aligned_gyro_yaw_rad.has_value() &&
                std::isfinite(*aligned_gyro_yaw_rad))
                   ? aligned_gyro_yaw_rad
                   : std::nullopt);
    if (!gyro_a.has_value() || !gyro_b.has_value()) {
      return newly_quarantined;
    }
    const double err_a_deg =
        std::abs(WrapAngleRad(a->pose_2d.yaw_rad - *gyro_a)) *
        vision::kRadToDeg;
    const double err_b_deg =
        std::abs(WrapAngleRad(b->pose_2d.yaw_rad - *gyro_b)) *
        vision::kRadToDeg;
    if (err_a_deg <= kQuarantineGyroGoodTolDeg &&
        err_b_deg >= kQuarantineGyroBadTolDeg) {
      ResetGoodCamera(states_[a->stable_key], a->sequence_number);
      if (RecordBadCamera(states_[b->stable_key], b->sequence_number, dist_m,
                          diff_deg)) {
        newly_quarantined.push_back(b->stable_key);
      }
    } else if (err_b_deg <= kQuarantineGyroGoodTolDeg &&
               err_a_deg >= kQuarantineGyroBadTolDeg) {
      ResetGoodCamera(states_[b->stable_key], b->sequence_number);
      if (RecordBadCamera(states_[a->stable_key], a->sequence_number, dist_m,
                          diff_deg)) {
        newly_quarantined.push_back(a->stable_key);
      }
    }
    return newly_quarantined;
  }

  // 3+ valid non-quarantined cameras: require a strictly unique largest
  // mutually-agreeing sibling cluster of size >= 2 before flagging outliers.
  if (n < kMinClusterCameras || n > kMaxBitmaskCameras) {
    return newly_quarantined;
  }

  const double eff_cluster_m =
      (std::isfinite(cluster_threshold_m) && cluster_threshold_m > 0.0)
          ? std::min(cluster_threshold_m, kQuarantineResidualThresholdM)
          : kQuarantineResidualThresholdM;
  const double eff_cluster_deg =
      (std::isfinite(cluster_threshold_deg) && cluster_threshold_deg > 0.0)
          ? std::min(cluster_threshold_deg, kQuarantineResidualThresholdDeg)
          : kQuarantineResidualThresholdDeg;

  std::vector<uint64_t> adj(n, 0u);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1u; j < n; ++j) {
      if (PoseDistM(active[i]->pose_2d, active[j]->pose_2d) <= eff_cluster_m &&
          PoseYawDiffDeg(active[i]->pose_2d, active[j]->pose_2d) <=
              eff_cluster_deg) {
        adj[i] |= (uint64_t{1} << j);
        adj[j] |= (uint64_t{1} << i);
      }
    }
  }

  const uint64_t all_mask =
      (n == kMaxBitmaskCameras) ? ~uint64_t{0} : ((uint64_t{1} << n) - 1u);
  std::vector<uint64_t> cliques;
  EnumerateMaximalCliques(0u, all_mask, 0u, adj, cliques);
  // Fail closed if clique enumeration hit the cap and may have missed a larger
  // consensus clique.
  if (cliques.size() >= kMaxEnumeratedCliques) {
    return newly_quarantined;
  }

  int best_size = 0;
  int best_count = 0;
  uint64_t best_mask = 0u;
  for (uint64_t mask : cliques) {
    const int sz = std::popcount(mask);
    if (sz > best_size) {
      best_size = sz;
      best_count = 1;
      best_mask = mask;
    } else if (sz == best_size) {
      best_count += 1;
    }
  }

  // Fail closed unless there is a unique majority consensus cluster >= 2.
  if (best_size < kMinConsensusCliqueSize || best_count != 1) {
    return newly_quarantined;
  }

  double sum_x = 0.0;
  double sum_y = 0.0;
  double sum_sin = 0.0;
  double sum_cos = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if ((best_mask & (uint64_t{1} << i)) == 0u) continue;
    sum_x += active[i]->pose_2d.x_m;
    sum_y += active[i]->pose_2d.y_m;
    sum_sin += std::sin(active[i]->pose_2d.yaw_rad);
    sum_cos += std::cos(active[i]->pose_2d.yaw_rad);
    ResetGoodCamera(states_[active[i]->stable_key], active[i]->sequence_number);
  }
  const double inv_sz = 1.0 / static_cast<double>(best_size);
  const Pose2d centroid{sum_x * inv_sz, sum_y * inv_sz,
                        std::atan2(sum_sin, sum_cos)};

  for (size_t i = 0; i < n; ++i) {
    if ((best_mask & (uint64_t{1} << i)) != 0u) continue;
    const auto* cam = active[i];
    const double dist_m = PoseDistM(cam->pose_2d, centroid);
    const double diff_deg = PoseYawDiffDeg(cam->pose_2d, centroid);
    if (dist_m > kQuarantineResidualThresholdM ||
        diff_deg > kQuarantineResidualThresholdDeg) {
      if (RecordBadCamera(states_[cam->stable_key], cam->sequence_number,
                          dist_m, diff_deg)) {
        newly_quarantined.push_back(cam->stable_key);
      }
    } else {
      ResetGoodCamera(states_[cam->stable_key], cam->sequence_number);
    }
  }

  return newly_quarantined;
}

bool CameraQuarantineMonitor::IsQuarantined(
    const std::string& stable_key) const {
  auto it = states_.find(stable_key);
  return it != states_.end() && it->second.quarantined;
}

CameraQuarantineState CameraQuarantineMonitor::GetState(
    const std::string& stable_key) const {
  auto it = states_.find(stable_key);
  if (it == states_.end()) return {};
  return it->second;
}

bool CameraQuarantineMonitor::Clear(const std::string& stable_key) {
  auto it = states_.find(stable_key);
  if (it == states_.end()) return false;
  const bool was_quarantined = it->second.quarantined;
  it->second = CameraQuarantineState{};
  return was_quarantined;
}

void CameraQuarantineMonitor::ResetStreak(const std::string& stable_key) {
  auto it = states_.find(stable_key);
  if (it == states_.end() || it->second.quarantined) return;
  it->second.consecutive_bad_frames = 0;
  it->second.last_evaluated_seq = 0;
  it->second.has_ewma = false;
  it->second.ewma_residual_m = 0.0;
  it->second.ewma_residual_deg = 0.0;
}

void CameraQuarantineMonitor::Remove(const std::string& stable_key) {
  states_.erase(stable_key);
}

void CameraQuarantineMonitor::ClearAll() { states_.clear(); }

}  // namespace vision::server
