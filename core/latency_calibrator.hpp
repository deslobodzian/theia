#pragma once

#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

#include "core/frame.hpp"
#include "core/gyro_history.hpp"
#include "core/time.hpp"

namespace vision {

// Fail-closed quality and search constants for spin-test latency calibration.
inline constexpr size_t kLatencyCalMinSamples = 20u;
inline constexpr double kLatencyCalMinSpanS = 1.0;
inline constexpr double kLatencyCalMinPeakOmegaDegS = 30.0;
inline constexpr double kLatencyCalMinPeakOmegaRadS =
    kLatencyCalMinPeakOmegaDegS * std::numbers::pi / 180.0;
inline constexpr double kLatencyCalMinRSquared = 0.70;
inline constexpr double kLatencyCalCoarseStepMs = 1.0;
inline constexpr double kLatencyCalFineTolMs = 0.05;

struct LatencyCalSample {
  // Frame effective capture timestamp (host monotonic steady_now_ns() domain)
  // that already had `base_latency_offset_ms` subtracted via
  // ComputeEffectiveCaptureNs (or raw midpoint when base_latency_offset_ms == 0).
  int64_t capture_time_ns{0};
  double vision_yaw_rad{0.0};
};

struct LatencyCalResult {
  bool ok{false};
  double solved_latency_offset_ms{0.0};
  double delta_latency_ms{0.0};
  double r_squared{0.0};
  double peak_omega_deg_s{0.0};
  size_t sample_count{0};
  std::string error;
};

// Pure offline/in-memory spin-test solver that estimates camera timestamp skew
// (`latency_offset_ms`) by cross-correlating unwrapped AprilTag pose yaw
// against unwrapped robot gyro yaw while spinning in place.
//
// Invariant to any constant heading offset between field yaw and gyro zero.
// Sign convention matches core/frame.hpp::CaptureMidpoint (positive
// `latency_offset_ms` subtracts delay from late host frame timestamps).
class LatencyCalibrator {
 public:
  [[nodiscard]] static LatencyCalResult Solve(
      const std::vector<LatencyCalSample>& vision_samples,
      const std::vector<GyroYawSample>& gyro_samples,
      double base_latency_offset_ms = 0.0);
};

}  // namespace vision
