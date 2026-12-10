#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "core/aruco_dict.hpp"

namespace vision {

// Default ChArUco board geometry optimized to print at 1:1 scale on both
// US Letter (279.4 x 215.9 mm) and A4 (297 x 210 mm) landscape paper:
// 9 x 6 squares -> 8 x 5 = 40 inner corners, 27 markers, 225 x 150 mm total.
inline constexpr int kDefaultCharucoSquaresX = 9;
inline constexpr int kDefaultCharucoSquaresY = 6;
inline constexpr int kMinCharucoSquares = 3;
inline constexpr int kMaxCharucoSquares = 20;
inline constexpr double kDefaultCharucoSquareSizeM = 0.025;
inline constexpr double kDefaultCharucoMarkerSizeM = 0.01875;
inline constexpr double kMaxCharucoMarkerToSquareRatio = 0.95;

// Minimum verified non-collinear inner chessboard corners required for a valid
// ChArUco detection (enables partial-occlusion & edge-of-frame calibration).
inline constexpr size_t kMinCharucoDetectedCorners = 6;

// Configuration matching OpenCV cv::aruco::CharucoBoard geometry.
struct CharucoBoardConfig {
  int squares_x{kDefaultCharucoSquaresX};
  int squares_y{kDefaultCharucoSquaresY};
  double square_size_m{kDefaultCharucoSquareSizeM};
  double marker_size_m{kDefaultCharucoMarkerSizeM};
  ArucoDictionaryId dictionary{ArucoDictionaryId::k5x5_100};
  // false = OpenCV 4.7+ standard (top-left square (0,0) is black);
  // true  = OpenCV 3.x-4.6 / PhotonVision legacy pattern (bottom-left (0,sy-1)
  //         is black, so even squares_y starts with marker 0 at top-left).
  bool legacy_pattern{false};
};

// Board-frame geometry of a single ArUco marker square on a ChArUco board.
struct CharucoMarkerLayout {
  int32_t marker_id{0};
  int square_col{0};  // 0 <= square_col < squares_x (left to right)
  int square_row{0};  // 0 <= square_row < squares_y (top to bottom)
  // Canonical marker corners (0=TL, 1=TR, 2=BR, 3=BL) in board meters (Z = 0).
  std::array<std::array<double, 2>, 4> corners_m{};
};

// Single refined inner chessboard corner on a ChArUco board.
struct CharucoCorner {
  // Row-major inner corner ID: ir * (squares_x - 1) + ic.
  int32_t corner_id{0};
  double obj_x_m{0.0};
  double obj_y_m{0.0};
  double img_u_px{0.0};
  double img_v_px{0.0};
};

// Result of running DetectCharucoBoard on a Gray8 frame.
struct CharucoDetectionResult {
  bool found{false};
  int squares_x{0};
  int squares_y{0};
  uint32_t markers_detected{0};
  // Sorted in ascending order of corner_id.
  std::vector<CharucoCorner> corners;
  std::string reason;
};

// Validates ChArUco board configuration bounds and dictionary capacity.
// Fails closed (returns false and populates *error if non-null) on any invalid
// dimension, non-finite/out-of-range physical size, or marker count exceeding
// the selected dictionary.
bool ValidateCharucoBoardConfig(const CharucoBoardConfig& config,
                                std::string* error = nullptr);

// Returns true iff board square (square_col, square_row) is a white square
// containing an ArUco marker (false = solid black chessboard square).
bool IsCharucoMarkerSquare(int square_col, int square_row, int squares_y,
                           bool legacy_pattern) noexcept;

// Returns total number of ArUco markers present on a ChArUco board.
int CharucoMarkerCount(int squares_x, int squares_y,
                       bool legacy_pattern) noexcept;

// Computes the canonical marker layouts (ID -> square & 4 corners in board
// meters) for a valid ChArUco board config. Returns empty vector if invalid.
std::vector<CharucoMarkerLayout> BuildCharucoMarkerLayout(
    const CharucoBoardConfig& config);

// Pure zero-OpenCV C++23 ChArUco board detector on Gray8 pixel buffers.
// If stride_bytes == 0, assumes tightly packed stride_bytes == width.
// Succeeds when >= kMinCharucoDetectedCorners (6) verified non-collinear inner
// chessboard corners are refined, supporting partial occlusion, uneven
// lighting, perspective tilt (~50 deg), and radial/fisheye distortion.
CharucoDetectionResult DetectCharucoBoard(std::span<const uint8_t> gray,
                                          int width, int height,
                                          const CharucoBoardConfig& config,
                                          int stride_bytes = 0);

}  // namespace vision
