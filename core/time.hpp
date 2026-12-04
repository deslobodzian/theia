#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <string_view>

namespace vision {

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
