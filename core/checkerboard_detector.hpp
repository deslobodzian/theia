#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vision {

// Valid inner-corner grid dimension bounds for checkerboard calibration targets.
inline constexpr int kMinCheckerboardDim = 3;
inline constexpr int kMaxCheckerboardDim = 20;

struct CheckerboardDetectionResult {
  bool found{false};
  int cols{0};
  int rows{0};
  // Detected inner corners in row-major order (r * cols + c), canonicalized
  // right-handed in image space (+col roughly +X, +row roughly +Y, with
  // positive 2D cross product).
  std::vector<std::array<double, 2>> corners_px;
  std::string reason;
};

// Detects an exact (expected_cols x expected_rows) inner-corner checkerboard in
// an 8-bit grayscale image. Uses a lighting-invariant multi-scale saddle +
// 2-fold circular symmetry detector, full-resolution iterative gradient
// subpixel refinement, and curved local lattice growth (handles perspective
// tilt up to ~50 deg and Brown-Conrady / Kannala-Brandt barrel/fisheye
// distortion). Fails closed on invalid inputs, missing/occluded corners, or
// dimension mismatch.
// If stride_bytes == 0, tightly packed rows (stride_bytes = width) are assumed.
CheckerboardDetectionResult DetectCheckerboard(
    std::span<const uint8_t> gray_pixels, uint32_t width, uint32_t height,
    int expected_cols, int expected_rows, uint32_t stride_bytes = 0);

}  // namespace vision
