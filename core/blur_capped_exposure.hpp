#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "core/camera_source.hpp"
#include "core/detector.hpp"
#include "core/frame.hpp"
#include "core/time.hpp"

namespace vision {

// Motion-blur-capped venue auto-exposure controller constants.
// Target 8-bit luma balances tag border contrast without blowing out white cells.
inline constexpr double kBlurCappedTargetLuma = 128.0;
// Symmetric hysteresis deadband around target luma to prevent hunting.
inline constexpr double kBlurCappedLumaDeadband = 14.0;
// Maximum hardware UVC update cadence (4 Hz = 250 ms interval) to avoid
// saturating USB EP0 control transfers during live capture.
inline constexpr int64_t kBlurCappedUpdateIntervalNs = 250LL * kNsPerMs;
// Sparse full-frame sampling grid dimensions (16x12 = 192 pixels -> < 5 us).
inline constexpr uint32_t kBlurCappedGridCols = 16u;
inline constexpr uint32_t kBlurCappedGridRows = 12u;
// Per-tag interior sparse grid dimension (4x4 = 16 pixels per detected tag).
inline constexpr uint32_t kBlurCappedTagGridDim = 4u;
// Quantization step matching UVC 1.1/1.5 100 us exposure ticks.
inline constexpr double kBlurCappedExposureQuantMs = 0.1;
// Minimum analog gain delta before issuing a hardware control update.
inline constexpr double kBlurCappedGainMinDelta = 0.5;

// Measures sparse-grid average 8-bit luma in [0, 255] with zero heap
// allocations (supports Gray8, Bgra8, Rgb8, Bgr8, Yuyv). When `tags` is
// non-null and contains valid corner quads, prioritizes luma inside detected
// tag bounding boxes; returns -1.0 if `frame` has no readable image data.
[[nodiscard]] double MeasureFrameLuma(
    const Frame& frame,
    const std::vector<TagDetection>* tags = nullptr) noexcept;

// Pure, stateful software auto-exposure controller that enforces a hard
// motion-blur shutter ceiling (`max_auto_exposure_ms`):
//   - Darker than target: ramp exposure up to `max_auto_exposure_ms` first,
//     then ramp analog gain up to `caps.max_gain`.
//   - Brighter than target: lower analog gain toward `caps.min_gain` first,
//     then reduce exposure toward `max(caps.min_exposure_ms, 0.2 ms)`.
// Rate-limited to 4 Hz and skips cleanly when manual exposure is unsupported.
class BlurCappedExposureController {
 public:
  void Reset() noexcept {
    has_last_update_ = false;
    last_update_ns_ = 0;
  }

  // Computes the next CameraControls if an update is warranted, or std::nullopt
  // when disabled, unsupported, rate-limited, inside deadband, or unchanged
  // after quantization.
  [[nodiscard]] std::optional<CameraControls> Step(
      const Frame& frame, const CameraControls& current,
      const ControlCapabilities& caps, int64_t now_ns,
      const std::vector<TagDetection>* tags = nullptr) noexcept;

 private:
  bool has_last_update_{false};
  int64_t last_update_ns_{0};
};

}  // namespace vision
