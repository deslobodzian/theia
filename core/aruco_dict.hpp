#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace vision {

// Canonical OpenCV 4.11 ArUco dictionaries supported for zero-OpenCV ChArUco
// calibration targets.
enum class ArucoDictionaryId : uint8_t {
  k4x4_50 = 0,
  k5x5_100 = 1,
  k6x6_250 = 2,
  kAprilTag36h11 = 3,
};

// Number of 90-degree clockwise rotations tested during marker decoding.
inline constexpr int kArucoRotationCount = 4;
// Width in cells of the black outer border surrounding every ArUco marker.
inline constexpr int kArucoBorderCells = 1;

// Metadata for a predefined ArUco marker dictionary.
struct ArucoDictionarySpec {
  ArucoDictionaryId id{ArucoDictionaryId::k5x5_100};
  std::string_view name;
  int marker_bits{0};          // Inner data grid dimension N (4, 5, or 6).
  int total_cells{0};          // N + 2 * kArucoBorderCells (includes border).
  int marker_count{0};         // Valid marker IDs are [0, marker_count).
  int max_correction_bits{0};  // Default max Hamming distance corrected.
};

// Strict fail-closed parser for canonical dictionary names:
// "4x4_50", "5x5_100", "6x6_250", "apriltag_36h11".
std::optional<ArucoDictionaryId> ParseArucoDictionaryId(
    std::string_view name) noexcept;

// Formats a canonical dictionary enum to its wire/config string.
std::string_view ArucoDictionaryIdToString(ArucoDictionaryId dict) noexcept;

// Returns static metadata for the given dictionary.
ArucoDictionarySpec GetArucoDictionarySpec(ArucoDictionaryId dict) noexcept;

// Returns the canonical N x N row-major bit matrix (1 = white, 0 = black,
// index = row * N + col, row 0 = top, col 0 = left) matching OpenCV 4.11
// cv::aruco::generateImageMarker(dict, marker_id, N + 2)[1..N, 1..N].
// Returns std::nullopt if marker_id is out of range for dict.
std::optional<std::vector<uint8_t>> GetArucoMarkerBits(
    ArucoDictionaryId dict, int32_t marker_id);

// Rotates a row-major N x N bit matrix clockwise by (quarter_turns % 4) * 90
// degrees in image coordinates (+col right, +row down).
// Returns std::nullopt on invalid dimension or mismatched buffer size.
std::optional<std::vector<uint8_t>> RotateArucoBitsCw(
    std::span<const uint8_t> bits, int marker_bits, int quarter_turns);

// Decodes a row-major N x N binary grid (values must be strictly 0 or 1)
// across all 4 rotations with Hamming error correction and ambiguous-tie
// rejection.
//
// Rotation convention:
//   If `bits` was sampled from clockwise quad corners (Q[0], Q[1], Q[2], Q[3])
//   using (0,0)->Q[0], (1,0)->Q[1], (1,1)->Q[2], (0,1)->Q[3], then `bits`
//   matches the canonical marker rotated clockwise by `(*out_rotation) * 90`
//   degrees, and the canonical marker corners (TL, TR, BR, BL) are:
//     canonical[j] = Q[(j + *out_rotation) % 4],  j in {0, 1, 2, 3}.
//
// Pass `max_correction_override >= 0` to override the dictionary's default
// max_correction_bits; values < 0 use the dictionary default.
// Fails closed (returns false) on invalid inputs, Hamming distance above cap,
// or ties between competing (marker_id, rotation) hypotheses.
bool DecodeArucoBits(ArucoDictionaryId dict, std::span<const uint8_t> bits,
                     int32_t* out_id, int* out_rotation,
                     int* out_hamming = nullptr,
                     int max_correction_override = -1) noexcept;

}  // namespace vision
