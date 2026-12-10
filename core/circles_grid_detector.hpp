#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vision {

// OpenCV CALIB_CB_ASYMMETRIC_GRID defaults and validation bounds.
// Default 4x11 at 18 mm spacing (with 11 mm dot diameter) produces a
// 137 x 191 mm pattern that fits both US Letter and A4 portrait with margins
// and a 100 mm verification scale bar.
inline constexpr int kDefaultCirclesGridCols = 4;
inline constexpr int kDefaultCirclesGridRows = 11;
inline constexpr int kMinCirclesGridCols = 3;
inline constexpr int kMaxCirclesGridCols = 15;
inline constexpr int kMinCirclesGridRows = 3;
inline constexpr int kMaxCirclesGridRows = 20;

inline constexpr double kDefaultCirclesGridSpacingM = 0.018;
inline constexpr double kDefaultCirclesGridDiameterM = 0.011;
inline constexpr double kMinCirclesGridSpacingM = 0.005;
inline constexpr double kMaxCirclesGridSpacingM = 1.0;

// Single matched circle correspondence on the planar target (board Z = 0).
struct CirclesGridPoint {
  double obj_x_m{0.0};
  double obj_y_m{0.0};
  double img_u_px{0.0};
  double img_v_px{0.0};
};

// Geometry configuration for an OpenCV CALIB_CB_ASYMMETRIC_GRID target.
struct CirclesGridConfig {
  int cols{kDefaultCirclesGridCols};
  int rows{kDefaultCirclesGridRows};
  double spacing_m{kDefaultCirclesGridSpacingM};
};

// Detection result returned by DetectAsymmetricCirclesGrid().
// When `found` is true, `points` contains exactly `cols * rows` entries in
// canonical row-major order `r * cols + c` with:
//   obj_x_m = (2 * c + (r % 2)) * spacing_m
//   obj_y_m = r * spacing_m
struct CirclesGridDetectionResult {
  bool found{false};
  int cols{0};
  int rows{0};
  std::vector<CirclesGridPoint> points;
  std::string reason;
};

// Validates asymmetric circles grid dimensions and spacing. Returns false and
// populates `error` (when non-null) if any bound or finiteness check fails.
bool IsValidCirclesGridConfig(const CirclesGridConfig& config,
                              std::string* error = nullptr);

// Computes canonical planar (X, Y) object coordinates in meters (Z = 0) for
// circle `(col, row)` under OpenCV CALIB_CB_ASYMMETRIC_GRID geometry.
std::array<double, 2> AsymmetricCirclesGridObjectPointM(
    int col, int row, double spacing_m) noexcept;

// Detects an OpenCV-compatible CALIB_CB_ASYMMETRIC_GRID calibration target in
// an 8-bit grayscale image (`gray_pixels`).
//
// `stride_bytes == 0` defaults to `width_px`. Fails closed (`found == false`)
// on invalid parameters, truncated buffers, missing/occluded circles, wrong
// grid dimensions, or ambiguous/folded topologies.
CirclesGridDetectionResult DetectAsymmetricCirclesGrid(
    std::span<const uint8_t> gray_pixels, uint32_t width_px,
    uint32_t height_px, int cols = kDefaultCirclesGridCols,
    int rows = kDefaultCirclesGridRows,
    double spacing_m = kDefaultCirclesGridSpacingM,
    uint32_t stride_bytes = 0);

CirclesGridDetectionResult DetectAsymmetricCirclesGrid(
    std::span<const uint8_t> gray_pixels, uint32_t width_px,
    uint32_t height_px, const CirclesGridConfig& config,
    uint32_t stride_bytes = 0);

}  // namespace vision
