#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <string_view>

namespace vision {

// Exact SI time-unit conversion factors shared across core, server, and adapters.
inline constexpr int64_t kNsPerUs = 1'000LL;
inline constexpr int64_t kNsPerMs = 1'000'000LL;
inline constexpr int64_t kNsPerS = 1'000'000'000LL;
inline constexpr double kMsPerS = 1'000.0;
inline constexpr double kUsPerMs = 1'000.0;
inline constexpr double kUsPerS = 1'000'000.0;
inline constexpr double kSecondsPerNs = 1e-9;
inline constexpr double kMsPerNs = 1e-6;
inline constexpr double kSecondsPerUs = 1e-6;

// Maximum frame age before health checks, fusion, capture watchdogs, and UI
// consider a camera feed stale.
inline constexpr double kStaleFrameThresholdMs = 500.0;
inline constexpr int64_t kStaleFrameThresholdNs = 500LL * kNsPerMs;

// Clamping bounds for bounded camera source/worker Stop() waits (prevents
// zero-wait spin or unbounded hangs when a USB/UVC driver wedges).
inline constexpr int kMinCameraStopTimeoutMs = 20;
inline constexpr int kMaxCameraStopTimeoutMs = 60'000;

// Monotonic host timestamp in nanoseconds (steady clock domain).
inline int64_t steady_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Optional callback invoked at the start of internal worker/capture threads
// so host frameworks (e.g. talOS) can configure OS thread priority / QoS
// without vision::core depending on the host framework.
using ThreadInitHook = std::function<void(std::string_view thread_name)>;

}  // namespace vision
