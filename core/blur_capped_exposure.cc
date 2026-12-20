#include "core/blur_capped_exposure.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace vision {
namespace {

// Floor on measured luma when computing exposure step ratio (avoids div-by-0).
constexpr double kMinMeasuredLumaFloor = 4.0;
// Damped multiplicative exposure step bounds per 4 Hz update tick.
constexpr double kExposureGrowMinRatio = 1.05;
constexpr double kExposureGrowMaxRatio = 1.45;
constexpr double kExposureShrinkMinRatio = 0.65;
constexpr double kExposureShrinkMaxRatio = 0.95;
// Fraction of full analog-gain range adjusted per 100% normalized luma error.
constexpr double kGainStepRangeFraction = 0.25;
// Half-step quantization tolerance when comparing quantized control values.
constexpr double kHalfStepScale = 0.5;

bool ReadPixelLuma(const Frame& frame, uint32_t x, uint32_t y,
                   uint8_t* luma_out) noexcept {
  const uint8_t* base = frame.data();
  if (!base || x >= frame.width() || y >= frame.height()) return false;
  const size_t bpp = BytesPerPixel(frame.format());
  const size_t row_off = static_cast<size_t>(y) * frame.stride();
  const size_t pix_off = row_off + static_cast<size_t>(x) * bpp;
  if (pix_off + bpp > frame.size()) return false;
  const uint8_t* p = base + pix_off;
  switch (frame.format()) {
    case PixelFormat::kGray8:
      *luma_out = p[0];
      return true;
    case PixelFormat::kYuyv:
      // Y0 U0 Y1 V0: byte 0 of each 2-byte pixel pair is BT.601 luma Y.
      *luma_out = p[0];
      return true;
    case PixelFormat::kRgb8:
      *luma_out = RgbToLumaBt601(p[0], p[1], p[2]);
      return true;
    case PixelFormat::kBgr8:
      *luma_out = RgbToLumaBt601(p[2], p[1], p[0]);
      return true;
    case PixelFormat::kBgra8:
      *luma_out = RgbToLumaBt601(p[2], p[1], p[0]);
      return true;
  }
  return false;
}

double SampleRectLuma(const Frame& frame, uint32_t x0, uint32_t y0, uint32_t x1,
                      uint32_t y1, uint32_t cols, uint32_t rows,
                      uint64_t* count_out) noexcept {
  if (x1 < x0 || y1 < y0 || cols == 0 || rows == 0) return 0.0;
  const uint32_t span_x = x1 - x0;
  const uint32_t span_y = y1 - y0;
  const uint32_t step_cols = std::min(cols, span_x + 1u);
  const uint32_t step_rows = std::min(rows, span_y + 1u);

  double sum = 0.0;
  uint64_t count = 0;
  for (uint32_t r = 0; r < step_rows; ++r) {
    const uint32_t y =
        y0 + static_cast<uint32_t>((static_cast<uint64_t>(2u * r + 1u) *
                                    static_cast<uint64_t>(span_y + 1u)) /
                                   static_cast<uint64_t>(2u * step_rows));
    const uint32_t clamped_y = std::min(y, y1);
    for (uint32_t c = 0; c < step_cols; ++c) {
      const uint32_t x =
          x0 + static_cast<uint32_t>((static_cast<uint64_t>(2u * c + 1u) *
                                      static_cast<uint64_t>(span_x + 1u)) /
                                     static_cast<uint64_t>(2u * step_cols));
      const uint32_t clamped_x = std::min(x, x1);
      uint8_t y_val = 0;
      if (ReadPixelLuma(frame, clamped_x, clamped_y, &y_val)) {
        sum += static_cast<double>(y_val);
        ++count;
      }
    }
  }
  if (count_out) *count_out += count;
  return sum;
}

double QuantizeExposureMs(double ms, double min_exp_ms,
                          double max_exp_ms) noexcept {
  const double clamped = std::clamp(ms, min_exp_ms, max_exp_ms);
  const double ticks = std::round(clamped / kBlurCappedExposureQuantMs);
  double quantized = ticks * kBlurCappedExposureQuantMs;
  if (quantized > max_exp_ms) {
    quantized =
        std::floor(max_exp_ms / kBlurCappedExposureQuantMs) *
        kBlurCappedExposureQuantMs;
  }
  return std::clamp(quantized, min_exp_ms, max_exp_ms);
}

}  // namespace

double MeasureFrameLuma(const Frame& frame,
                        const std::vector<TagDetection>* tags) noexcept {
  if (!frame.holds_image()) return -1.0;
  const uint32_t w = frame.width();
  const uint32_t h = frame.height();
  if (w == 0 || h == 0) return -1.0;

  // Prefer luma sampled inside detected AprilTag bounding boxes when present
  // so tag interior contrast stays optimal under bright arena spotlights.
  if (tags != nullptr && !tags->empty()) {
    double tag_sum = 0.0;
    uint64_t tag_count = 0;
    for (const auto& tag : *tags) {
      bool finite = true;
      double min_x = static_cast<double>(w);
      double max_x = -1.0;
      double min_y = static_cast<double>(h);
      double max_y = -1.0;
      for (const auto& corner : tag.corners_px) {
        if (!std::isfinite(corner[0]) || !std::isfinite(corner[1])) {
          finite = false;
          break;
        }
        min_x = std::min(min_x, corner[0]);
        max_x = std::max(max_x, corner[0]);
        min_y = std::min(min_y, corner[1]);
        max_y = std::max(max_y, corner[1]);
      }
      if (!finite || max_x < 0.0 || max_y < 0.0 ||
          min_x >= static_cast<double>(w) || min_y >= static_cast<double>(h)) {
        continue;
      }
      const uint32_t x0 = static_cast<uint32_t>(
          std::clamp(std::floor(min_x), 0.0, static_cast<double>(w - 1u)));
      const uint32_t x1 = static_cast<uint32_t>(
          std::clamp(std::ceil(max_x), 0.0, static_cast<double>(w - 1u)));
      const uint32_t y0 = static_cast<uint32_t>(
          std::clamp(std::floor(min_y), 0.0, static_cast<double>(h - 1u)));
      const uint32_t y1 = static_cast<uint32_t>(
          std::clamp(std::ceil(max_y), 0.0, static_cast<double>(h - 1u)));
      tag_sum += SampleRectLuma(frame, x0, y0, x1, y1, kBlurCappedTagGridDim,
                                kBlurCappedTagGridDim, &tag_count);
    }
    if (tag_count > 0) {
      return tag_sum / static_cast<double>(tag_count);
    }
  }

  uint64_t count = 0;
  const double sum = SampleRectLuma(frame, 0u, 0u, w - 1u, h - 1u,
                                    kBlurCappedGridCols, kBlurCappedGridRows,
                                    &count);
  if (count == 0) return -1.0;
  return sum / static_cast<double>(count);
}

std::optional<CameraControls> BlurCappedExposureController::Step(
    const Frame& frame, const CameraControls& current,
    const ControlCapabilities& caps, int64_t now_ns,
    const std::vector<TagDetection>* tags) noexcept {
  if (!current.blur_capped_ae || !caps.manual_exposure_supported) {
    return std::nullopt;
  }
  if (has_last_update_ && now_ns >= last_update_ns_ &&
      (now_ns - last_update_ns_) < kBlurCappedUpdateIntervalNs) {
    return std::nullopt;
  }

  const double caps_min_exp =
      (std::isfinite(caps.min_exposure_ms) && caps.min_exposure_ms > 0.0)
          ? caps.min_exposure_ms
          : kMinBlurCappedMaxExposureMs;
  const double caps_max_exp =
      (std::isfinite(caps.max_exposure_ms) && caps.max_exposure_ms >= caps_min_exp)
          ? caps.max_exposure_ms
          : kMaxBlurCappedMaxExposureMs;
  const double user_cap_ms =
      IsValidBlurCappedMaxExposureMs(current.max_auto_exposure_ms)
          ? current.max_auto_exposure_ms
          : kDefaultBlurCappedMaxExposureMs;

  // Never exceed the user's motion-blur shutter ceiling.
  const double max_exp_ms = std::min(caps_max_exp, user_cap_ms);
  const double min_exp_ms =
      std::min(max_exp_ms, std::max(caps_min_exp, kMinBlurCappedMaxExposureMs));

  const double min_gain =
      std::isfinite(caps.min_gain) ? caps.min_gain : kDefaultMinGain;
  const double max_gain =
      (std::isfinite(caps.max_gain) && caps.max_gain >= min_gain)
          ? caps.max_gain
          : min_gain;
  const bool gain_supported =
      caps.manual_gain_supported && (max_gain > min_gain);

  const double luma = MeasureFrameLuma(frame, tags);
  if (!(luma >= 0.0) || !std::isfinite(luma)) {
    return std::nullopt;
  }

  CameraControls next = current;
  next.auto_exposure = false;
  next.auto_gain = false;
  next.max_auto_exposure_ms = user_cap_ms;
  next.exposure_ms = std::isfinite(current.exposure_ms)
                         ? std::clamp(current.exposure_ms, min_exp_ms, max_exp_ms)
                         : min_exp_ms;
  next.gain = std::isfinite(current.gain)
                  ? std::clamp(current.gain, min_gain, max_gain)
                  : min_gain;

  const double err = kBlurCappedTargetLuma - luma;
  if (err > kBlurCappedLumaDeadband) {
    // Scene is too dark: raise exposure first up to max_auto_exposure_ms,
    // then ramp analog gain if already at the shutter ceiling.
    if (next.exposure_ms < max_exp_ms - kHalfStepScale * kBlurCappedExposureQuantMs) {
      const double safe_luma = std::max(luma, kMinMeasuredLumaFloor);
      const double ratio =
          std::clamp(std::sqrt(kBlurCappedTargetLuma / safe_luma),
                     kExposureGrowMinRatio, kExposureGrowMaxRatio);
      const double grown =
          std::max(next.exposure_ms * ratio,
                   next.exposure_ms + kBlurCappedExposureQuantMs);
      next.exposure_ms = std::min(max_exp_ms, grown);
    } else if (gain_supported && next.gain < max_gain) {
      const double norm_err = err / kBlurCappedTargetLuma;
      const double step = std::max(
          kBlurCappedGainMinDelta,
          norm_err * (max_gain - min_gain) * kGainStepRangeFraction);
      next.gain = std::min(max_gain, next.gain + step);
    }
  } else if (err < -kBlurCappedLumaDeadband) {
    // Scene is too bright: drop analog gain toward min_gain first to minimize
    // sensor noise, then reduce exposure time.
    if (gain_supported &&
        next.gain > min_gain + kHalfStepScale * kBlurCappedGainMinDelta) {
      const double norm_err = (-err) / kBlurCappedTargetLuma;
      const double step = std::max(
          kBlurCappedGainMinDelta,
          norm_err * (max_gain - min_gain) * kGainStepRangeFraction);
      next.gain = std::max(min_gain, next.gain - step);
    } else if (next.exposure_ms >
               min_exp_ms + kHalfStepScale * kBlurCappedExposureQuantMs) {
      const double safe_luma = std::max(luma, kMinMeasuredLumaFloor);
      const double ratio =
          std::clamp(std::sqrt(kBlurCappedTargetLuma / safe_luma),
                     kExposureShrinkMinRatio, kExposureShrinkMaxRatio);
      const double shrunk =
          std::min(next.exposure_ms * ratio,
                   next.exposure_ms - kBlurCappedExposureQuantMs);
      next.exposure_ms = std::max(min_exp_ms, shrunk);
    }
  }

  next.exposure_ms = QuantizeExposureMs(next.exposure_ms, min_exp_ms, max_exp_ms);
  next.gain = std::clamp(next.gain, min_gain, max_gain);

  const bool cur_exp_in_range =
      std::isfinite(current.exposure_ms) && current.exposure_ms >= 0.0 &&
      current.exposure_ms <= caps_max_exp;
  const int64_t cur_exp_ticks =
      cur_exp_in_range
          ? static_cast<int64_t>(
                std::llround(current.exposure_ms / kBlurCappedExposureQuantMs))
          : -1;
  const int64_t next_exp_ticks = static_cast<int64_t>(
      std::llround(next.exposure_ms / kBlurCappedExposureQuantMs));
  const bool exp_changed = (next_exp_ticks != cur_exp_ticks);
  const bool gain_changed =
      !std::isfinite(current.gain) ||
      (std::abs(next.gain - current.gain) >= kBlurCappedGainMinDelta) ||
      (next.gain == min_gain && current.gain > min_gain) ||
      (next.gain == max_gain && current.gain < max_gain);
  const bool mode_changed = (next.auto_exposure != current.auto_exposure) ||
                            (next.auto_gain != current.auto_gain);

  if (!exp_changed && !gain_changed && !mode_changed) {
    return std::nullopt;
  }

  last_update_ns_ = now_ns;
  has_last_update_ = true;
  return next;
}

}  // namespace vision
