#include "core/latency_calibrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace vision {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr double kRadToDeg = 180.0 / std::numbers::pi;
// Golden-section search ratio: (sqrt(5) - 1) / 2.
constexpr double kGoldenRatioInv = 0.6180339887498948482;
// Sliding window bounds for robust gyro angular-rate estimation.
constexpr double kOmegaMinWindowS = 0.02;
constexpr double kOmegaMaxGapS = 0.25;
// Maximum gyro sample gap across which linear interpolation is trusted.
constexpr int64_t kMaxGyroInterpGapNs = 500LL * kNsPerMs;
// Minimum vision yaw variance (rad^2) required to compute a meaningful R^2.
constexpr double kMinVisionYawVarianceRad2 = 1e-4;
// Maximum golden-section refinement iterations (safety cap).
constexpr int kMaxRefineIters = 64;

double WrapPi(double angle_rad) noexcept {
  const double wrapped = std::remainder(angle_rad, kTwoPi);
  return std::isfinite(wrapped) ? wrapped : 0.0;
}

struct UnwrappedSample {
  int64_t timestamp_ns{0};
  double yaw_rad{0.0};
};

std::vector<UnwrappedSample> SortDedupeAndUnwrapVision(
    const std::vector<LatencyCalSample>& raw) {
  std::vector<UnwrappedSample> out;
  out.reserve(raw.size());
  for (const auto& s : raw) {
    if (!std::isfinite(s.vision_yaw_rad) || s.capture_time_ns <= 0) continue;
    out.push_back(UnwrappedSample{s.capture_time_ns, WrapPi(s.vision_yaw_rad)});
  }
  std::sort(out.begin(), out.end(),
            [](const UnwrappedSample& a, const UnwrappedSample& b) {
              return a.timestamp_ns < b.timestamp_ns;
            });
  std::vector<UnwrappedSample> deduped;
  deduped.reserve(out.size());
  for (const auto& s : out) {
    if (!deduped.empty() && deduped.back().timestamp_ns == s.timestamp_ns) {
      deduped.back() = s;
    } else {
      deduped.push_back(s);
    }
  }
  for (size_t i = 1; i < deduped.size(); ++i) {
    const double delta = WrapPi(deduped[i].yaw_rad - deduped[i - 1].yaw_rad);
    deduped[i].yaw_rad = deduped[i - 1].yaw_rad + delta;
  }
  return deduped;
}

std::vector<UnwrappedSample> SortDedupeAndUnwrapGyro(
    const std::vector<GyroYawSample>& raw) {
  std::vector<UnwrappedSample> out;
  out.reserve(raw.size());
  for (const auto& s : raw) {
    if (!std::isfinite(s.yaw_rad) || s.timestamp_ns <= 0) continue;
    out.push_back(UnwrappedSample{s.timestamp_ns, WrapPi(s.yaw_rad)});
  }
  std::sort(out.begin(), out.end(),
            [](const UnwrappedSample& a, const UnwrappedSample& b) {
              return a.timestamp_ns < b.timestamp_ns;
            });
  std::vector<UnwrappedSample> deduped;
  deduped.reserve(out.size());
  for (const auto& s : out) {
    if (!deduped.empty() && deduped.back().timestamp_ns == s.timestamp_ns) {
      deduped.back() = s;
    } else {
      deduped.push_back(s);
    }
  }
  for (size_t i = 1; i < deduped.size(); ++i) {
    const double delta = WrapPi(deduped[i].yaw_rad - deduped[i - 1].yaw_rad);
    deduped[i].yaw_rad = deduped[i - 1].yaw_rad + delta;
  }
  return deduped;
}

double ComputePeakOmegaRadS(const std::vector<UnwrappedSample>& gyro) noexcept {
  if (gyro.size() < 2) return 0.0;
  double peak = 0.0;
  size_t j = 0;
  for (size_t i = 0; i < gyro.size(); ++i) {
    if (j <= i) j = i + 1;
    while (j + 1 < gyro.size()) {
      const uint64_t diff_ns =
          static_cast<uint64_t>(gyro[j].timestamp_ns) -
          static_cast<uint64_t>(gyro[i].timestamp_ns);
      const double dt_s = static_cast<double>(diff_ns) * kSecondsPerNs;
      if (dt_s >= kOmegaMinWindowS) break;
      ++j;
    }
    if (j >= gyro.size()) break;
    const uint64_t diff_ns =
        static_cast<uint64_t>(gyro[j].timestamp_ns) -
        static_cast<uint64_t>(gyro[i].timestamp_ns);
    const double dt_s = static_cast<double>(diff_ns) * kSecondsPerNs;
    if (dt_s > 0.0 && dt_s <= kOmegaMaxGapS) {
      const double omega = std::abs(gyro[j].yaw_rad - gyro[i].yaw_rad) / dt_s;
      if (std::isfinite(omega)) {
        peak = std::max(peak, omega);
      }
    }
  }
  return peak;
}

bool InterpolateUnwrappedGyro(const std::vector<UnwrappedSample>& gyro,
                              int64_t query_ns, double* yaw_out) noexcept {
  if (gyro.empty() || !yaw_out) return false;
  if (query_ns < gyro.front().timestamp_ns ||
      query_ns > gyro.back().timestamp_ns) {
    return false;
  }
  auto upper = std::lower_bound(
      gyro.begin(), gyro.end(), query_ns,
      [](const UnwrappedSample& s, int64_t ts) { return s.timestamp_ns < ts; });
  if (upper == gyro.end()) return false;
  if (upper->timestamp_ns == query_ns) {
    *yaw_out = upper->yaw_rad;
    return true;
  }
  if (upper == gyro.begin()) return false;
  const auto lower = upper - 1;
  if (upper->timestamp_ns <= lower->timestamp_ns) return false;
  const uint64_t span_ns =
      static_cast<uint64_t>(upper->timestamp_ns) -
      static_cast<uint64_t>(lower->timestamp_ns);
  if (span_ns == 0 || span_ns > static_cast<uint64_t>(kMaxGyroInterpGapNs)) {
    return false;
  }
  const double alpha =
      static_cast<double>(static_cast<uint64_t>(query_ns) -
                          static_cast<uint64_t>(lower->timestamp_ns)) /
      static_cast<double>(span_ns);
  *yaw_out = lower->yaw_rad + alpha * (upper->yaw_rad - lower->yaw_rad);
  return std::isfinite(*yaw_out);
}

struct DeltaEval {
  bool valid{false};
  double mse{std::numeric_limits<double>::infinity()};
  double r_squared{0.0};
  size_t used_samples{0};
};

DeltaEval EvaluateDeltaMs(const std::vector<UnwrappedSample>& vision,
                          const std::vector<UnwrappedSample>& gyro,
                          double delta_ms,
                          std::vector<double>* v_buf,
                          std::vector<double>* g_buf) {
  DeltaEval res;
  if (!std::isfinite(delta_ms)) return res;
  const int64_t delta_ns =
      static_cast<int64_t>(std::llround(delta_ms * static_cast<double>(kNsPerMs)));
  v_buf->clear();
  g_buf->clear();
  double sum_diff = 0.0;
  double sum_v = 0.0;
  for (const auto& vs : vision) {
    // Positive delta_ms means frame timestamp was still late; true exposure
    // happened earlier at (capture_time_ns - delta_ns).
    if ((delta_ns > 0 &&
         vs.timestamp_ns < std::numeric_limits<int64_t>::min() + delta_ns) ||
        (delta_ns < 0 &&
         vs.timestamp_ns > std::numeric_limits<int64_t>::max() + delta_ns)) {
      continue;
    }
    const int64_t query_ns = vs.timestamp_ns - delta_ns;
    double g_yaw = 0.0;
    if (!InterpolateUnwrappedGyro(gyro, query_ns, &g_yaw)) continue;
    v_buf->push_back(vs.yaw_rad);
    g_buf->push_back(g_yaw);
    sum_diff += (vs.yaw_rad - g_yaw);
    sum_v += vs.yaw_rad;
  }

  const size_t n = v_buf->size();
  if (n < kLatencyCalMinSamples) return res;

  const double inv_n = 1.0 / static_cast<double>(n);
  const double mean_diff = sum_diff * inv_n;
  const double mean_v = sum_v * inv_n;
  double sse = 0.0;
  double sst = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double err = ((*v_buf)[i] - (*g_buf)[i]) - mean_diff;
    const double dv = (*v_buf)[i] - mean_v;
    sse += err * err;
    sst += dv * dv;
  }
  if (!std::isfinite(sse) || !std::isfinite(sst) ||
      sst < kMinVisionYawVarianceRad2) {
    return res;
  }

  res.valid = true;
  res.used_samples = n;
  res.mse = sse * inv_n;
  res.r_squared = 1.0 - (sse / sst);
  return res;
}

}  // namespace

LatencyCalResult LatencyCalibrator::Solve(
    const std::vector<LatencyCalSample>& vision_samples,
    const std::vector<GyroYawSample>& gyro_samples,
    double base_latency_offset_ms) {
  LatencyCalResult out;
  if (!std::isfinite(base_latency_offset_ms)) {
    out.error = "base_latency_offset_ms must be finite";
    return out;
  }
  const double base_clamped =
      std::clamp(base_latency_offset_ms, -kMaxLatencyOffsetMs,
                 kMaxLatencyOffsetMs);

  const auto vision = SortDedupeAndUnwrapVision(vision_samples);
  const auto gyro = SortDedupeAndUnwrapGyro(gyro_samples);
  out.sample_count = vision.size();

  if (vision.size() < kLatencyCalMinSamples) {
    out.error = "insufficient vision pose samples (need >= " +
                std::to_string(kLatencyCalMinSamples) + ", got " +
                std::to_string(vision.size()) + ")";
    return out;
  }
  if (gyro.size() < kLatencyCalMinSamples) {
    out.error =
        "insufficient robot gyro samples (enable NT4 IMU gyro topic and spin "
        "robot >= 30 deg/s; need >= " +
        std::to_string(kLatencyCalMinSamples) + ", got " +
        std::to_string(gyro.size()) + ")";
    return out;
  }

  const double span_s =
      static_cast<double>(static_cast<uint64_t>(vision.back().timestamp_ns) -
                          static_cast<uint64_t>(vision.front().timestamp_ns)) *
      kSecondsPerNs;
  if (!(span_s >= kLatencyCalMinSpanS)) {
    out.error = "spin-test capture span too short (need >= 1.0 s)";
    return out;
  }

  const double peak_omega_rad_s = ComputePeakOmegaRadS(gyro);
  out.peak_omega_deg_s = peak_omega_rad_s * kRadToDeg;
  if (!std::isfinite(peak_omega_rad_s) ||
      peak_omega_rad_s < kLatencyCalMinPeakOmegaRadS) {
    out.error = "robot spin rate too slow for latency calibration (need >= " +
                std::to_string(static_cast<int>(kLatencyCalMinPeakOmegaDegS)) +
                " deg/s)";
    return out;
  }

  const double min_delta_ms = -kMaxLatencyOffsetMs - base_clamped;
  const double max_delta_ms = kMaxLatencyOffsetMs - base_clamped;

  // Prefer the common interior vision-sample subset whose shifted timestamps
  // stay inside [gyro.front, gyro.back] across ALL candidate deltas, so edge
  // sample drop-off at extreme deltas cannot artificially lower MSE.
  const int64_t min_delta_ns = static_cast<int64_t>(
      std::llround(min_delta_ms * static_cast<double>(kNsPerMs)));
  const int64_t max_delta_ns = static_cast<int64_t>(
      std::llround(max_delta_ms * static_cast<double>(kNsPerMs)));
  const int64_t gyro_lo = gyro.front().timestamp_ns;
  const int64_t gyro_hi = gyro.back().timestamp_ns;
  auto checked_sub = [](int64_t a, int64_t b, int64_t* out) noexcept -> bool {
    if ((b > 0 && a < std::numeric_limits<int64_t>::min() + b) ||
        (b < 0 && a > std::numeric_limits<int64_t>::max() + b)) {
      return false;
    }
    *out = a - b;
    return true;
  };
  std::vector<UnwrappedSample> common_vision;
  common_vision.reserve(vision.size());
  for (const auto& vs : vision) {
    int64_t t_lo = 0;
    int64_t t_hi = 0;
    if (checked_sub(vs.timestamp_ns, max_delta_ns, &t_lo) &&
        checked_sub(vs.timestamp_ns, min_delta_ns, &t_hi) &&
        t_lo >= gyro_lo && t_hi <= gyro_hi) {
      common_vision.push_back(vs);
    }
  }
  const std::vector<UnwrappedSample>& eval_vision =
      (common_vision.size() >= kLatencyCalMinSamples) ? common_vision : vision;

  std::vector<double> v_buf;
  std::vector<double> g_buf;
  v_buf.reserve(eval_vision.size());
  g_buf.reserve(eval_vision.size());

  // 1. Coarse 1 ms sweep across all valid latency offsets.
  bool found_any = false;
  double best_delta_ms = 0.0;
  DeltaEval best_eval;
  const int steps = static_cast<int>(
      std::ceil((max_delta_ms - min_delta_ms) / kLatencyCalCoarseStepMs));
  for (int i = 0; i <= steps; ++i) {
    const double d = std::min(
        max_delta_ms, min_delta_ms + static_cast<double>(i) * kLatencyCalCoarseStepMs);
    const DeltaEval ev = EvaluateDeltaMs(eval_vision, gyro, d, &v_buf, &g_buf);
    if (ev.valid && (!found_any || ev.mse < best_eval.mse)) {
      found_any = true;
      best_delta_ms = d;
      best_eval = ev;
    }
  }
  if (!found_any) {
    out.error =
        "vision and gyro timestamps do not overlap sufficiently for calibration";
    return out;
  }

  // 2. Golden-section refinement around the coarse optimum to < 0.05 ms.
  double lo = std::max(min_delta_ms, best_delta_ms - kLatencyCalCoarseStepMs);
  double hi = std::min(max_delta_ms, best_delta_ms + kLatencyCalCoarseStepMs);
  double x1 = hi - kGoldenRatioInv * (hi - lo);
  double x2 = lo + kGoldenRatioInv * (hi - lo);
  DeltaEval f1 = EvaluateDeltaMs(eval_vision, gyro, x1, &v_buf, &g_buf);
  DeltaEval f2 = EvaluateDeltaMs(eval_vision, gyro, x2, &v_buf, &g_buf);

  for (int iter = 0; iter < kMaxRefineIters && (hi - lo) > kLatencyCalFineTolMs;
       ++iter) {
    const double m1 = f1.valid ? f1.mse : std::numeric_limits<double>::infinity();
    const double m2 = f2.valid ? f2.mse : std::numeric_limits<double>::infinity();
    if (m1 <= m2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - kGoldenRatioInv * (hi - lo);
      f1 = EvaluateDeltaMs(eval_vision, gyro, x1, &v_buf, &g_buf);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + kGoldenRatioInv * (hi - lo);
      f2 = EvaluateDeltaMs(eval_vision, gyro, x2, &v_buf, &g_buf);
    }
  }

  const double mid = 0.5 * (lo + hi);
  const DeltaEval f_mid = EvaluateDeltaMs(eval_vision, gyro, mid, &v_buf, &g_buf);
  for (const auto& cand : {std::pair{x1, f1}, std::pair{x2, f2},
                           std::pair{mid, f_mid}}) {
    if (cand.second.valid && cand.second.mse < best_eval.mse) {
      best_delta_ms = cand.first;
      best_eval = cand.second;
    }
  }

  out.sample_count = best_eval.used_samples;
  out.r_squared = std::isfinite(best_eval.r_squared) ? best_eval.r_squared : 0.0;
  out.delta_latency_ms = best_delta_ms;

  if (!best_eval.valid || !std::isfinite(best_eval.r_squared) ||
      best_eval.r_squared < kLatencyCalMinRSquared) {
    out.error =
        "low vision-gyro yaw correlation (R^2 below 0.70; ensure tags stay in "
        "view while spinning steadily)";
    return out;
  }

  out.ok = true;
  out.solved_latency_offset_ms =
      std::clamp(base_clamped + best_delta_ms, -kMaxLatencyOffsetMs,
                 kMaxLatencyOffsetMs);
  return out;
}

}  // namespace vision
