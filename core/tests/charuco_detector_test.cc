#include "core/charuco_detector.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "core/aruco_dict.hpp"

namespace vision {
namespace {

constexpr double kDegToRad = std::numbers::pi / 180.0;
constexpr double kMaxAllowedMeanErrorPx = 0.15;
constexpr double kMaxAllowedSingleCornerErrorPx = 0.50;
constexpr int kSupersampleGridDim = 4;
constexpr double kRayIntersectMinNz = 1e-9;
constexpr double kUndistortTol = 1e-11;
constexpr int kUndistortMaxIters = 20;

enum class SyntheticDistortion {
  kNone,
  kBrownConrady,
  kKannalaBrandt,
};

struct SyntheticCamera {
  int width{640};
  int height{480};
  double fx{560.0};
  double fy{560.0};
  double cx{320.0};
  double cy{240.0};
  SyntheticDistortion distortion{SyntheticDistortion::kNone};
  // Brown-Conrady: k1, k2, p1, p2, k3
  double k1{0.0};
  double k2{0.0};
  double p1{0.0};
  double p2{0.0};
  double k3{0.0};
  // Kannala-Brandt equidistant fisheye: k1..k4
  std::array<double, 4> kb_k{0.0, 0.0, 0.0, 0.0};

  // Projects a 3D camera-frame point (X, Y, Z > 0) to image pixels (u, v).
  bool Project(double xc, double yc, double zc, double* out_u,
               double* out_v) const noexcept {
    if (zc <= 1e-6) return false;
    const double xn = xc / zc;
    const double yn = yc / zc;

    double xd = xn;
    double yd = yn;
    if (distortion == SyntheticDistortion::kBrownConrady) {
      const double r2 = xn * xn + yn * yn;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
      yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    } else if (distortion == SyntheticDistortion::kKannalaBrandt) {
      const double r = std::hypot(xn, yn);
      if (r > 1e-12) {
        const double theta = std::atan(r);
        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double theta_d =
            theta * (1.0 + kb_k[0] * t2 + kb_k[1] * t4 + kb_k[2] * t6 +
                     kb_k[3] * t8);
        const double scale = theta_d / r;
        xd = xn * scale;
        yd = yn * scale;
      }
    }

    *out_u = fx * xd + cx;
    *out_v = fy * yd + cy;
    return std::isfinite(*out_u) && std::isfinite(*out_v);
  }

  // Undistorts image pixel (u, v) to normalized camera ray (xn, yn, 1).
  bool Unproject(double u, double v, double* out_xn,
                 double* out_yn) const noexcept {
    const double xd = (u - cx) / fx;
    const double yd = (v - cy) / fy;

    if (distortion == SyntheticDistortion::kNone) {
      *out_xn = xd;
      *out_yn = yd;
      return true;
    }

    if (distortion == SyntheticDistortion::kKannalaBrandt) {
      const double rd = std::hypot(xd, yd);
      if (rd < 1e-12) {
        *out_xn = 0.0;
        *out_yn = 0.0;
        return true;
      }
      double theta = rd;
      for (int i = 0; i < kUndistortMaxIters; ++i) {
        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double f = theta * (1.0 + kb_k[0] * t2 + kb_k[1] * t4 +
                                  kb_k[2] * t6 + kb_k[3] * t8) -
                         rd;
        const double df = 1.0 + 3.0 * kb_k[0] * t2 + 5.0 * kb_k[1] * t4 +
                          7.0 * kb_k[2] * t6 + 9.0 * kb_k[3] * t8;
        if (std::abs(df) < 1e-9) return false;
        const double step = f / df;
        theta -= step;
        if (std::abs(step) < kUndistortTol) break;
      }
      if (theta < 0.0 || theta >= 0.49 * std::numbers::pi) return false;
      const double r = std::tan(theta);
      const double scale = r / rd;
      *out_xn = xd * scale;
      *out_yn = yd * scale;
      return std::isfinite(*out_xn) && std::isfinite(*out_yn);
    }

    // Brown-Conrady Newton iteration with exact 2x2 Jacobian.
    double xn = xd;
    double yn = yd;
    for (int i = 0; i < kUndistortMaxIters; ++i) {
      const double r2 = xn * xn + yn * yn;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      const double dr_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;

      const double fx_val =
          xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn) - xd;
      const double fy_val =
          yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn - yd;
      if (fx_val * fx_val + fy_val * fy_val < kUndistortTol * kUndistortTol) {
        break;
      }

      const double j00 =
          radial + 2.0 * xn * xn * dr_dr2 + 2.0 * p1 * yn + 6.0 * p2 * xn;
      const double j01 =
          2.0 * xn * yn * dr_dr2 + 2.0 * p1 * xn + 2.0 * p2 * yn;
      const double j10 =
          2.0 * xn * yn * dr_dr2 + 2.0 * p1 * xn + 2.0 * p2 * yn;
      const double j11 =
          radial + 2.0 * yn * yn * dr_dr2 + 6.0 * p1 * yn + 2.0 * p2 * xn;
      const double det = j00 * j11 - j01 * j10;
      if (std::abs(det) < 1e-12) return false;
      xn -= (j11 * fx_val - j01 * fy_val) / det;
      yn -= (-j10 * fx_val + j00 * fy_val) / det;
    }
    *out_xn = xn;
    *out_yn = yn;
    return std::isfinite(xn) && std::isfinite(yn);
  }
};

struct BoardPose {
  // Euler angles (degrees): roll around Z, pitch around X, yaw around Y.
  double roll_deg{0.0};
  double pitch_deg{0.0};
  double yaw_deg{0.0};
  // Camera-frame position of board center (meters).
  double tx_m{0.0};
  double ty_m{0.0};
  double tz_m{0.55};
};

struct RenderEffects {
  // Multiplicative linear illumination gradient across image (u=0..W, v=0..H).
  double grad_u{0.0};
  double grad_v{0.0};
  double black_level{20.0};
  double white_level{235.0};
  // Optional dark circular occluder in pixel coordinates (radius <= 0 disables).
  double occluder_u_px{0.0};
  double occluder_v_px{0.0};
  double occluder_radius_px{0.0};
  uint8_t occluder_gray{110};
  // Optional deterministic additive noise amplitude (gray levels).
  double noise_amp_gray{0.0};
};

struct Mat3 {
  std::array<double, 9> m{};
};

Mat3 MakeRotationRzyx(double roll_deg, double pitch_deg,
                      double yaw_deg) noexcept {
  const double rz = roll_deg * kDegToRad;
  const double rx = pitch_deg * kDegToRad;
  const double ry = yaw_deg * kDegToRad;
  const double cz = std::cos(rz);
  const double sz = std::sin(rz);
  const double cx = std::cos(rx);
  const double sx = std::sin(rx);
  const double cy = std::cos(ry);
  const double sy = std::sin(ry);

  // R = Rz * Ry * Rx
  Mat3 r{};
  r.m[0] = cz * cy;
  r.m[1] = cz * sy * sx - sz * cx;
  r.m[2] = cz * sy * cx + sz * sx;
  r.m[3] = sz * cy;
  r.m[4] = sz * sy * sx + cz * cx;
  r.m[5] = sz * sy * cx - cz * sx;
  r.m[6] = -sy;
  r.m[7] = cy * sx;
  r.m[8] = cy * cx;
  return r;
}

struct RenderedCharucoScene {
  std::vector<uint8_t> gray;
  // Ground-truth inner chessboard corners keyed by corner_id.
  std::map<int32_t, std::array<double, 2>> gt_corners_px;
};

// Pure zero-OpenCV ray-cast 4x4 supersampled synthetic ChArUco board renderer.
RenderedCharucoScene RenderSyntheticCharuco(
    const SyntheticCamera& cam, const CharucoBoardConfig& config,
    const BoardPose& pose, const RenderEffects& fx = {}) {
  RenderedCharucoScene scene{};
  scene.gray.assign(static_cast<size_t>(cam.width * cam.height), 128u);

  const ArucoDictionarySpec dict_spec =
      GetArucoDictionarySpec(config.dictionary);
  const std::vector<CharucoMarkerLayout> layouts =
      BuildCharucoMarkerLayout(config);

  // Pre-build lookup table from square (r, c) -> marker bit vector.
  std::vector<std::vector<uint8_t>> sq_bits(
      static_cast<size_t>(config.squares_x * config.squares_y));
  for (const CharucoMarkerLayout& lay : layouts) {
    const auto bits = GetArucoMarkerBits(config.dictionary, lay.marker_id);
    if (bits.has_value()) {
      sq_bits[static_cast<size_t>(lay.square_row * config.squares_x +
                                  lay.square_col)] = *bits;
    }
  }

  const double board_w =
      static_cast<double>(config.squares_x) * config.square_size_m;
  const double board_h =
      static_cast<double>(config.squares_y) * config.square_size_m;
  const double quiet_margin_m = 0.6 * config.square_size_m;
  const double pad_m = 0.5 * (config.square_size_m - config.marker_size_m);

  const Mat3 rot =
      MakeRotationRzyx(pose.roll_deg, pose.pitch_deg, pose.yaw_deg);
  // Board origin (0,0) in camera coords so board center sits at (tx, ty, tz).
  const double half_w = 0.5 * board_w;
  const double half_h = 0.5 * board_h;
  const double t0_x = pose.tx_m - (rot.m[0] * half_w + rot.m[1] * half_h);
  const double t0_y = pose.ty_m - (rot.m[3] * half_w + rot.m[4] * half_h);
  const double t0_z = pose.tz_m - (rot.m[6] * half_w + rot.m[7] * half_h);

  // Plane normal n = R * [0, 0, 1]^T; plane equation n . (P_cam - t0) = 0.
  const double nx = rot.m[2];
  const double ny = rot.m[5];
  const double nz = rot.m[8];
  const double plane_d = nx * t0_x + ny * t0_y + nz * t0_z;

  // Record exact ground-truth pixel projections of every inner chessboard corner.
  const int inner_cols = config.squares_x - 1;
  const int inner_rows = config.squares_y - 1;
  for (int ir = 0; ir < inner_rows; ++ir) {
    for (int ic = 0; ic < inner_cols; ++ic) {
      const double ox = static_cast<double>(ic + 1) * config.square_size_m;
      const double oy = static_cast<double>(ir + 1) * config.square_size_m;
      const double xc = rot.m[0] * ox + rot.m[1] * oy + t0_x;
      const double yc = rot.m[3] * ox + rot.m[4] * oy + t0_y;
      const double zc = rot.m[6] * ox + rot.m[7] * oy + t0_z;
      double u = 0.0;
      double v = 0.0;
      if (cam.Project(xc, yc, zc, &u, &v)) {
        scene.gt_corners_px[static_cast<int32_t>(ir * inner_cols + ic)] = {u,
                                                                           v};
      }
    }
  }

  const auto eval_board_albedo = [&](double bx, double by) noexcept -> double {
    // Background wall behind the printed paper sheet.
    if (bx < -quiet_margin_m || by < -quiet_margin_m ||
        bx > board_w + quiet_margin_m || by > board_h + quiet_margin_m) {
      return 0.55;
    }
    // White paper margin around the board.
    if (bx < 0.0 || by < 0.0 || bx >= board_w || by >= board_h) {
      return 1.0;
    }
    const int sc =
        std::clamp(static_cast<int>(std::floor(bx / config.square_size_m)), 0,
                   config.squares_x - 1);
    const int sr =
        std::clamp(static_cast<int>(std::floor(by / config.square_size_m)), 0,
                   config.squares_y - 1);

    if (!IsCharucoMarkerSquare(sc, sr, config.squares_y,
                               config.legacy_pattern)) {
      return 0.0;  // Solid black chessboard square.
    }

    const double lx = bx - static_cast<double>(sc) * config.square_size_m;
    const double ly = by - static_cast<double>(sr) * config.square_size_m;
    if (lx < pad_m || ly < pad_m || lx >= config.square_size_m - pad_m ||
        ly >= config.square_size_m - pad_m) {
      return 1.0;  // White margin surrounding the marker.
    }

    const double mx = (lx - pad_m) / config.marker_size_m;
    const double my = (ly - pad_m) / config.marker_size_m;
    const int g = dict_spec.total_cells;
    const int n = dict_spec.marker_bits;
    const int cell_c = std::clamp(static_cast<int>(std::floor(mx * g)), 0, g - 1);
    const int cell_r = std::clamp(static_cast<int>(std::floor(my * g)), 0, g - 1);
    if (cell_c == 0 || cell_c == g - 1 || cell_r == 0 || cell_r == g - 1) {
      return 0.0;  // 1-cell black marker border.
    }
    const auto& bits = sq_bits[static_cast<size_t>(sr * config.squares_x + sc)];
    if (bits.empty()) return 1.0;
    return bits[static_cast<size_t>((cell_r - 1) * n + (cell_c - 1))] != 0u
               ? 1.0
               : 0.0;
  };

  constexpr double kInvSamples =
      1.0 / static_cast<double>(kSupersampleGridDim * kSupersampleGridDim);

  for (int y = 0; y < cam.height; ++y) {
    for (int x = 0; x < cam.width; ++x) {
      if (fx.occluder_radius_px > 0.0 &&
          std::hypot(static_cast<double>(x) - fx.occluder_u_px,
                     static_cast<double>(y) - fx.occluder_v_px) <=
              fx.occluder_radius_px) {
        scene.gray[static_cast<size_t>(y * cam.width + x)] = fx.occluder_gray;
        continue;
      }

      double albedo_sum = 0.0;
      for (int sy = 0; sy < kSupersampleGridDim; ++sy) {
        const double sub_v =
            static_cast<double>(y) - 0.5 +
            (static_cast<double>(sy) + 0.5) /
                static_cast<double>(kSupersampleGridDim);
        for (int sx = 0; sx < kSupersampleGridDim; ++sx) {
          const double sub_u =
              static_cast<double>(x) - 0.5 +
              (static_cast<double>(sx) + 0.5) /
                  static_cast<double>(kSupersampleGridDim);
          double rx = 0.0;
          double ry = 0.0;
          if (!cam.Unproject(sub_u, sub_v, &rx, &ry)) {
            albedo_sum += 0.55;
            continue;
          }
          const double denom = nx * rx + ny * ry + nz;
          if (std::abs(denom) < kRayIntersectMinNz) {
            albedo_sum += 0.55;
            continue;
          }
          const double lambda = plane_d / denom;
          if (lambda <= 0.0) {
            albedo_sum += 0.55;
            continue;
          }
          const double dx = lambda * rx - t0_x;
          const double dy = lambda * ry - t0_y;
          const double dz = lambda - t0_z;
          // Board coords = R^T * (P_cam - t0).
          const double bx = rot.m[0] * dx + rot.m[3] * dy + rot.m[6] * dz;
          const double by = rot.m[1] * dx + rot.m[4] * dy + rot.m[7] * dz;
          albedo_sum += eval_board_albedo(bx, by);
        }
      }

      const double albedo = albedo_sum * kInvSamples;
      double val =
          fx.black_level + albedo * (fx.white_level - fx.black_level);

      const double u_norm =
          static_cast<double>(x) / std::max(1.0, static_cast<double>(cam.width - 1)) -
          0.5;
      const double v_norm =
          static_cast<double>(y) / std::max(1.0, static_cast<double>(cam.height - 1)) -
          0.5;
      const double illum = std::max(0.25, 1.0 + fx.grad_u * u_norm + fx.grad_v * v_norm);
      val *= illum;

      if (fx.noise_amp_gray > 0.0) {
        // Deterministic hash noise for reproducible hermetic testing.
        uint32_t h = static_cast<uint32_t>(x * 374761393u + y * 668265263u);
        h = (h ^ (h >> 13)) * 1274126177u;
        const double u01 = static_cast<double>(h & 0xFFFFu) / 65535.0;
        val += (u01 * 2.0 - 1.0) * fx.noise_amp_gray;
      }

      const int clamped =
          std::clamp(static_cast<int>(std::round(val)), 0, 255);
      scene.gray[static_cast<size_t>(y * cam.width + x)] =
          static_cast<uint8_t>(clamped);
    }
  }

  return scene;
}

struct CornerAccuracyStats {
  double mean_error_px{0.0};
  double max_error_px{0.0};
  size_t matched{0};
};

CornerAccuracyStats EvaluateCornerAccuracy(
    const CharucoDetectionResult& det,
    const std::map<int32_t, std::array<double, 2>>& gt_corners_px,
    const CharucoBoardConfig& config) {
  CornerAccuracyStats stats{};
  const int inner_cols = config.squares_x - 1;
  double sum_err = 0.0;
  int32_t prev_id = -1;
  for (const CharucoCorner& c : det.corners) {
    EXPECT_GT(c.corner_id, prev_id) << "corners must be strictly sorted by ID";
    prev_id = c.corner_id;

    const int ic = c.corner_id % inner_cols;
    const int ir = c.corner_id / inner_cols;
    EXPECT_NEAR(c.obj_x_m, static_cast<double>(ic + 1) * config.square_size_m,
                1e-12);
    EXPECT_NEAR(c.obj_y_m, static_cast<double>(ir + 1) * config.square_size_m,
                1e-12);

    const auto it = gt_corners_px.find(c.corner_id);
    EXPECT_NE(it, gt_corners_px.end())
        << "unexpected corner_id=" << c.corner_id;
    if (it == gt_corners_px.end()) continue;

    const double err =
        std::hypot(c.img_u_px - it->second[0], c.img_v_px - it->second[1]);
    sum_err += err;
    stats.max_error_px = std::max(stats.max_error_px, err);
    ++stats.matched;
  }
  if (stats.matched > 0) {
    stats.mean_error_px = sum_err / static_cast<double>(stats.matched);
  }
  return stats;
}

// ============================================================================
// 1. Canonical OpenCV ArUco Dictionary Tests
// ============================================================================

TEST(ArucoDictTest, ParseAndFormatRoundTripAndFailClosed) {
  const std::array<std::pair<ArucoDictionaryId, std::string_view>, 4> kCases = {{
      {ArucoDictionaryId::k4x4_50, "4x4_50"},
      {ArucoDictionaryId::k5x5_100, "5x5_100"},
      {ArucoDictionaryId::k6x6_250, "6x6_250"},
      {ArucoDictionaryId::kAprilTag36h11, "apriltag_36h11"},
  }};

  for (const auto& [dict, name] : kCases) {
    EXPECT_EQ(ArucoDictionaryIdToString(dict), name);
    const auto parsed = ParseArucoDictionaryId(name);
    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(*parsed, dict);
    const ArucoDictionarySpec spec = GetArucoDictionarySpec(dict);
    EXPECT_EQ(spec.name, name);
    EXPECT_EQ(spec.total_cells, spec.marker_bits + 2);
    EXPECT_GT(spec.marker_count, 0);
  }

  EXPECT_FALSE(ParseArucoDictionaryId("").has_value());
  EXPECT_FALSE(ParseArucoDictionaryId("4X4_50").has_value());
  EXPECT_FALSE(ParseArucoDictionaryId("5x5_250").has_value());
  EXPECT_FALSE(ParseArucoDictionaryId("tag36h11").has_value());
  EXPECT_FALSE(ParseArucoDictionaryId("unknown").has_value());
}

TEST(ArucoDictTest, AllDictionariesRoundTripAcrossAllIdsAndRotations) {
  const std::array<ArucoDictionaryId, 4> kDicts = {
      ArucoDictionaryId::k4x4_50,
      ArucoDictionaryId::k5x5_100,
      ArucoDictionaryId::k6x6_250,
      ArucoDictionaryId::kAprilTag36h11,
  };

  for (const ArucoDictionaryId dict : kDicts) {
    const ArucoDictionarySpec spec = GetArucoDictionarySpec(dict);
    EXPECT_FALSE(GetArucoMarkerBits(dict, -1).has_value());
    EXPECT_FALSE(GetArucoMarkerBits(dict, spec.marker_count).has_value());

    for (int32_t id = 0; id < spec.marker_count; ++id) {
      const auto bits = GetArucoMarkerBits(dict, id);
      ASSERT_TRUE(bits.has_value()) << "dict=" << spec.name << " id=" << id;
      ASSERT_EQ(bits->size(),
                static_cast<size_t>(spec.marker_bits * spec.marker_bits));

      for (int rot = 0; rot < kArucoRotationCount; ++rot) {
        const auto rotated = RotateArucoBitsCw(*bits, spec.marker_bits, rot);
        ASSERT_TRUE(rotated.has_value());

        int32_t dec_id = -1;
        int dec_rot = -1;
        int dec_hamming = -1;
        ASSERT_TRUE(DecodeArucoBits(dict, *rotated, &dec_id, &dec_rot,
                                    &dec_hamming))
            << "dict=" << spec.name << " id=" << id << " rot=" << rot;
        EXPECT_EQ(dec_id, id);
        EXPECT_EQ(dec_rot, rot);
        EXPECT_EQ(dec_hamming, 0);
      }
    }
  }
}

TEST(ArucoDictTest, ErrorCorrectionAndAmbiguousTieRejection) {
  const std::array<ArucoDictionaryId, 4> kDicts = {
      ArucoDictionaryId::k4x4_50,
      ArucoDictionaryId::k5x5_100,
      ArucoDictionaryId::k6x6_250,
      ArucoDictionaryId::kAprilTag36h11,
  };

  // Single-bit noise correction across all 4 dictionaries and rotations.
  for (const ArucoDictionaryId dict : kDicts) {
    const ArucoDictionarySpec spec = GetArucoDictionarySpec(dict);
    const int32_t sample_id = std::min(17, spec.marker_count - 1);
    const auto bits = GetArucoMarkerBits(dict, sample_id);
    ASSERT_TRUE(bits.has_value());

    for (int rot = 0; rot < kArucoRotationCount; ++rot) {
      auto noisy = *RotateArucoBitsCw(*bits, spec.marker_bits, rot);
      const size_t flip_idx = static_cast<size_t>(rot * 3 + 1) % noisy.size();
      noisy[flip_idx] ^= 1u;

      int32_t dec_id = -1;
      int dec_rot = -1;
      int dec_hamming = -1;
      ASSERT_TRUE(
          DecodeArucoBits(dict, noisy, &dec_id, &dec_rot, &dec_hamming));
      EXPECT_EQ(dec_id, sample_id);
      EXPECT_EQ(dec_rot, rot);
      EXPECT_EQ(dec_hamming, 1);
    }
  }

  // Two-bit noise correction on 5x5_100.
  {
    const auto bits = GetArucoMarkerBits(ArucoDictionaryId::k5x5_100, 12);
    ASSERT_TRUE(bits.has_value());
    auto noisy = *bits;
    noisy[2] ^= 1u;
    noisy[19] ^= 1u;
    int32_t dec_id = -1;
    int dec_rot = -1;
    int dec_hamming = -1;
    ASSERT_TRUE(DecodeArucoBits(ArucoDictionaryId::k5x5_100, noisy, &dec_id,
                                &dec_rot, &dec_hamming));
    EXPECT_EQ(dec_id, 12);
    EXPECT_EQ(dec_rot, 0);
    EXPECT_EQ(dec_hamming, 2);

    // Three bit flips exceed default max_correction_bits = 2 -> fail closed.
    noisy[7] ^= 1u;
    EXPECT_FALSE(DecodeArucoBits(ArucoDictionaryId::k5x5_100, noisy, &dec_id,
                                 &dec_rot, &dec_hamming));
  }

  // Ambiguous Hamming tie rejection: find a pair of 4x4_50 markers at exact
  // Hamming distance 4 and craft the exact distance-2 midpoint bit grid.
  {
    const auto spec = GetArucoDictionarySpec(ArucoDictionaryId::k4x4_50);
    std::optional<std::vector<uint8_t>> midpoint;
    for (int32_t i = 0; i < spec.marker_count && !midpoint.has_value(); ++i) {
      const auto bi = *GetArucoMarkerBits(ArucoDictionaryId::k4x4_50, i);
      for (int32_t j = i + 1; j < spec.marker_count; ++j) {
        const auto bj = *GetArucoMarkerBits(ArucoDictionaryId::k4x4_50, j);
        std::vector<size_t> diffs;
        for (size_t k = 0; k < bi.size(); ++k) {
          if (bi[k] != bj[k]) diffs.push_back(k);
        }
        if (diffs.size() == 4) {
          auto mid = bi;
          mid[diffs[0]] ^= 1u;
          mid[diffs[1]] ^= 1u;
          midpoint = std::move(mid);
          break;
        }
      }
    }
    ASSERT_TRUE(midpoint.has_value());
    int32_t dec_id = -1;
    int dec_rot = -1;
    // Even with max_correction_override = 2, an equal-distance tie MUST fail!
    EXPECT_FALSE(DecodeArucoBits(ArucoDictionaryId::k4x4_50, *midpoint, &dec_id,
                                 &dec_rot, nullptr, 2));
  }

  // Invalid inputs fail closed.
  {
    int32_t dec_id = -1;
    int dec_rot = -1;
    std::vector<uint8_t> bad_val(16, 0u);
    bad_val[3] = 2u;
    EXPECT_FALSE(DecodeArucoBits(ArucoDictionaryId::k4x4_50, bad_val, &dec_id,
                                 &dec_rot));
    std::vector<uint8_t> wrong_len(15, 0u);
    EXPECT_FALSE(DecodeArucoBits(ArucoDictionaryId::k4x4_50, wrong_len, &dec_id,
                                 &dec_rot));
    std::vector<uint8_t> zeros(16, 0u);
    EXPECT_FALSE(DecodeArucoBits(ArucoDictionaryId::k4x4_50, zeros, nullptr,
                                 &dec_rot));
    EXPECT_FALSE(DecodeArucoBits(ArucoDictionaryId::k4x4_50, zeros, &dec_id,
                                 nullptr));
  }
}

// ============================================================================
// 2. Board Geometry & Config Validation Tests
// ============================================================================

TEST(CharucoConfigTest, ValidationBoundsAndLayoutParity) {
  CharucoBoardConfig cfg{};
  std::string err;
  EXPECT_TRUE(ValidateCharucoBoardConfig(cfg, &err)) << err;
  EXPECT_EQ(CharucoMarkerCount(9, 6, false), 27);
  EXPECT_EQ(CharucoMarkerCount(9, 6, true), 27);

  // Verify OpenCV 4.7+ standard vs legacy parity on even vs odd squares_y.
  EXPECT_FALSE(IsCharucoMarkerSquare(0, 0, 6, false));
  EXPECT_TRUE(IsCharucoMarkerSquare(1, 0, 6, false));
  EXPECT_TRUE(IsCharucoMarkerSquare(0, 0, 6, true));
  EXPECT_FALSE(IsCharucoMarkerSquare(1, 0, 6, true));
  // Odd squares_y (e.g. 5x7): standard and legacy have identical parity!
  EXPECT_FALSE(IsCharucoMarkerSquare(0, 0, 7, false));
  EXPECT_FALSE(IsCharucoMarkerSquare(0, 0, 7, true));
  EXPECT_TRUE(IsCharucoMarkerSquare(1, 0, 7, false));
  EXPECT_TRUE(IsCharucoMarkerSquare(1, 0, 7, true));

  // Boundary acceptance.
  CharucoBoardConfig edge_ok = cfg;
  edge_ok.squares_x = kMinCharucoSquares;
  edge_ok.squares_y = kMinCharucoSquares;
  edge_ok.marker_size_m = edge_ok.square_size_m * kMaxCharucoMarkerToSquareRatio;
  EXPECT_TRUE(ValidateCharucoBoardConfig(edge_ok, &err)) << err;

  // Fail-closed invalid bounds.
  auto check_invalid = [](CharucoBoardConfig bad) {
    std::string reason;
    EXPECT_FALSE(ValidateCharucoBoardConfig(bad, &reason));
    EXPECT_FALSE(reason.empty());
  };

  CharucoBoardConfig b = cfg;
  b.squares_x = 2;
  check_invalid(b);

  b = cfg;
  b.squares_y = 21;
  check_invalid(b);

  b = cfg;
  b.square_size_m = 0.0;
  check_invalid(b);

  b = cfg;
  b.square_size_m = std::numeric_limits<double>::quiet_NaN();
  check_invalid(b);

  b = cfg;
  b.marker_size_m = cfg.square_size_m * 0.96;
  check_invalid(b);

  b = cfg;
  b.marker_size_m = -0.01;
  check_invalid(b);

  // 11x11 board needs 60 markers (> 50 markers in 4x4_50).
  b = cfg;
  b.squares_x = 11;
  b.squares_y = 11;
  b.dictionary = ArucoDictionaryId::k4x4_50;
  check_invalid(b);
}

// ============================================================================
// 3. Zero-OpenCV ChArUco Detector Accuracy, Distortion & Occlusion Tests
// ============================================================================

TEST(CharucoDetectorTest, DefaultBoardAllFourOrientationsSubpixelAccuracy) {
  SyntheticCamera cam{};
  cam.width = 960;
  cam.height = 720;
  cam.fx = 820.0;
  cam.fy = 820.0;
  cam.cx = 480.0;
  cam.cy = 360.0;

  CharucoBoardConfig cfg{};  // Default 9x6, 25 mm / 18.75 mm, 5x5_100
  for (const double roll_deg : {0.0, 90.0, 180.0, 270.0}) {
    BoardPose pose{};
    pose.roll_deg = roll_deg;
    pose.pitch_deg = 8.0;
    pose.yaw_deg = -6.0;
    pose.tz_m = 0.48;

    const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
    const auto res =
        DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
    ASSERT_TRUE(res.found) << "roll=" << roll_deg << " reason=" << res.reason;
    EXPECT_EQ(res.squares_x, cfg.squares_x);
    EXPECT_EQ(res.squares_y, cfg.squares_y);
    EXPECT_EQ(res.markers_detected, 27u);
    EXPECT_EQ(res.corners.size(), 40u);

    const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
    EXPECT_EQ(stats.matched, 40u);
    EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx)
        << "roll=" << roll_deg;
    EXPECT_LT(stats.max_error_px, kMaxAllowedSingleCornerErrorPx)
        << "roll=" << roll_deg;
  }
}

TEST(CharucoDetectorTest, AllFourDictionariesDetectAccurately) {
  SyntheticCamera cam{};
  cam.width = 960;
  cam.height = 720;
  cam.fx = 820.0;
  cam.fy = 820.0;
  cam.cx = 480.0;
  cam.cy = 360.0;

  BoardPose pose{};
  pose.roll_deg = 12.0;
  pose.pitch_deg = 15.0;
  pose.yaw_deg = -12.0;
  pose.tz_m = 0.48;

  for (const ArucoDictionaryId dict :
       {ArucoDictionaryId::k4x4_50, ArucoDictionaryId::k5x5_100,
        ArucoDictionaryId::k6x6_250, ArucoDictionaryId::kAprilTag36h11}) {
    CharucoBoardConfig cfg{};
    cfg.dictionary = dict;

    const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
    const auto res =
        DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
    ASSERT_TRUE(res.found) << "dict=" << ArucoDictionaryIdToString(dict)
                           << " reason=" << res.reason;
    EXPECT_GE(res.markers_detected, 24u);
    EXPECT_GE(res.corners.size(), 36u);

    const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
    EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx)
        << "dict=" << ArucoDictionaryIdToString(dict);
  }
}

TEST(CharucoDetectorTest, SteepPerspectiveTiltAndStrongLightingGradient) {
  SyntheticCamera cam{};
  cam.width = 1024;
  cam.height = 768;
  cam.fx = 880.0;
  cam.fy = 880.0;
  cam.cx = 512.0;
  cam.cy = 384.0;

  CharucoBoardConfig cfg{};
  BoardPose pose{};
  pose.roll_deg = 14.0;
  pose.pitch_deg = 32.0;
  pose.yaw_deg = -28.0;  // ~41 deg combined tilt from optical axis
  pose.tz_m = 0.44;

  RenderEffects fx{};
  fx.grad_u = 0.85;  // Strong left-to-right lighting gradient (~3x ratio)
  fx.grad_v = -0.45;
  fx.black_level = 25.0;
  fx.white_level = 220.0;
  fx.noise_amp_gray = 4.0;

  const auto scene = RenderSyntheticCharuco(cam, cfg, pose, fx);
  const auto res = DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
  ASSERT_TRUE(res.found) << res.reason;
  EXPECT_GE(res.markers_detected, 20u);
  EXPECT_GE(res.corners.size(), 32u);

  const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
  EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx);
  EXPECT_LT(stats.max_error_px, kMaxAllowedSingleCornerErrorPx);
}

TEST(CharucoDetectorTest, BrownConradyBarrelDistortionSubpixelAccuracy) {
  SyntheticCamera cam{};
  cam.width = 1024;
  cam.height = 768;
  cam.fx = 740.0;
  cam.fy = 740.0;
  cam.cx = 512.0;
  cam.cy = 384.0;
  cam.distortion = SyntheticDistortion::kBrownConrady;
  cam.k1 = -0.34;
  cam.k2 = 0.14;
  cam.p1 = 0.002;
  cam.p2 = -0.002;
  cam.k3 = -0.02;

  CharucoBoardConfig cfg{};
  BoardPose pose{};
  pose.roll_deg = -8.0;
  pose.pitch_deg = 22.0;
  pose.yaw_deg = 18.0;
  pose.tz_m = 0.36;

  const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
  const auto res = DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
  ASSERT_TRUE(res.found) << res.reason;
  EXPECT_GE(res.markers_detected, 22u);
  EXPECT_GE(res.corners.size(), 34u);

  const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
  EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx);
  EXPECT_LT(stats.max_error_px, kMaxAllowedSingleCornerErrorPx);
}

TEST(CharucoDetectorTest, KannalaBrandtFisheyeDistortionSubpixelAccuracy) {
  SyntheticCamera cam{};
  cam.width = 1024;
  cam.height = 768;
  cam.fx = 460.0;
  cam.fy = 460.0;
  cam.cx = 512.0;
  cam.cy = 384.0;
  cam.distortion = SyntheticDistortion::kKannalaBrandt;
  cam.kb_k = {-0.04, 0.015, -0.003, 0.0005};

  CharucoBoardConfig cfg{};
  BoardPose pose{};
  pose.roll_deg = 10.0;
  pose.pitch_deg = 20.0;
  pose.yaw_deg = -18.0;
  pose.tx_m = 0.04;
  pose.ty_m = -0.02;
  pose.tz_m = 0.24;  // Wide FOV spanning strongly curved fisheye periphery

  const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
  const auto res = DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
  ASSERT_TRUE(res.found) << res.reason;
  EXPECT_GE(res.markers_detected, 20u);
  EXPECT_GE(res.corners.size(), 30u);

  const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
  EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx);
  EXPECT_LT(stats.max_error_px, kMaxAllowedSingleCornerErrorPx);
}

TEST(CharucoDetectorTest, PartialEdgeOfFrameCropAndInteriorOcclusion) {
  // Part A: ~48% of the board cropped outside right & bottom frame borders
  // under Kannala-Brandt fisheye distortion.
  {
    SyntheticCamera cam{};
    cam.width = 960;
    cam.height = 720;
    cam.fx = 620.0;
    cam.fy = 620.0;
    cam.cx = 480.0;
    cam.cy = 360.0;
    cam.distortion = SyntheticDistortion::kKannalaBrandt;
    cam.kb_k = {-0.03, 0.01, -0.002, 0.0};

    CharucoBoardConfig cfg{};
    BoardPose pose{};
    pose.roll_deg = 5.0;
    pose.pitch_deg = 10.0;
    pose.yaw_deg = -8.0;
    pose.tx_m = 0.24;  // Shift right + down so ~48% of corners are outside frame
    pose.ty_m = 0.05;
    pose.tz_m = 0.24;

    const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
    size_t gt_in_frame = 0;
    for (const auto& [id, p] : scene.gt_corners_px) {
      if (p[0] >= 3.0 && p[0] <= static_cast<double>(cam.width - 4) &&
          p[1] >= 3.0 && p[1] <= static_cast<double>(cam.height - 4)) {
        ++gt_in_frame;
      }
    }
    ASSERT_GE(gt_in_frame, 16u);
    ASSERT_LE(gt_in_frame, 24u);

    const auto res =
        DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
    ASSERT_TRUE(res.found) << res.reason;
    EXPECT_GE(res.corners.size(), 14u);
    EXPECT_LE(res.corners.size(), gt_in_frame);

    const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
    EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx);
    EXPECT_LT(stats.max_error_px, kMaxAllowedSingleCornerErrorPx);
  }

  // Part B: Opaque circular occluder covering the middle of the board;
  // occluded corners must fail closed while visible corners decode accurately.
  {
    SyntheticCamera cam{};
    cam.width = 960;
    cam.height = 720;
    cam.fx = 820.0;
    cam.fy = 820.0;
    cam.cx = 480.0;
    cam.cy = 360.0;

    CharucoBoardConfig cfg{};
    BoardPose pose{};
    pose.tz_m = 0.46;

    RenderEffects fx{};
    fx.occluder_u_px = 480.0;
    fx.occluder_v_px = 360.0;
    fx.occluder_radius_px = 95.0;
    fx.occluder_gray = 120;

    const auto scene = RenderSyntheticCharuco(cam, cfg, pose, fx);
    const auto res =
        DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
    ASSERT_TRUE(res.found) << res.reason;
    EXPECT_GE(res.corners.size(), 20u);
    EXPECT_LT(res.corners.size(), 36u);

    // Every returned corner must lie strictly outside the occluder.
    for (const CharucoCorner& c : res.corners) {
      EXPECT_GT(std::hypot(c.img_u_px - fx.occluder_u_px,
                           c.img_v_px - fx.occluder_v_px),
                fx.occluder_radius_px - 1.0)
          << "occluded corner leaked through: id=" << c.corner_id;
    }
    const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
    EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx);
  }
}

TEST(CharucoDetectorTest, LegacyPatternAndStandardPatternBothSupported) {
  SyntheticCamera cam{};
  cam.width = 960;
  cam.height = 720;
  cam.fx = 820.0;
  cam.fy = 820.0;
  cam.cx = 480.0;
  cam.cy = 360.0;

  BoardPose pose{};
  pose.pitch_deg = 12.0;
  pose.yaw_deg = 10.0;
  pose.tz_m = 0.48;

  // Test both even squares_y (9x6, where legacy flips square parity) and odd
  // squares_y (7x5, where legacy matches standard).
  for (const auto [sx, sy] : std::array<std::pair<int, int>, 2>{{{9, 6}, {7, 5}}}) {
    for (const bool legacy : {false, true}) {
      CharucoBoardConfig cfg{};
      cfg.squares_x = sx;
      cfg.squares_y = sy;
      cfg.legacy_pattern = legacy;

      const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
      const auto res =
          DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
      ASSERT_TRUE(res.found)
          << "sx=" << sx << " sy=" << sy << " legacy=" << legacy
          << " reason=" << res.reason;
      const size_t expected_corners = static_cast<size_t>((sx - 1) * (sy - 1));
      EXPECT_EQ(res.corners.size(), expected_corners);

      const auto stats = EvaluateCornerAccuracy(res, scene.gt_corners_px, cfg);
      EXPECT_LT(stats.mean_error_px, kMaxAllowedMeanErrorPx);

      // For even squares_y (9x6), detecting with the opposite legacy_pattern
      // flag MUST fail closed because marker positions & saddle polarity invert.
      if ((sy & 1) == 0) {
        CharucoBoardConfig wrong_cfg = cfg;
        wrong_cfg.legacy_pattern = !legacy;
        const auto wrong_res =
            DetectCharucoBoard(scene.gray, cam.width, cam.height, wrong_cfg);
        EXPECT_FALSE(wrong_res.found)
            << "mismatched legacy_pattern must fail closed on even squares_y";
      }
    }
  }
}

TEST(CharucoDetectorTest, StridedGray8BufferMatchesPackedResult) {
  SyntheticCamera cam{};
  cam.width = 800;
  cam.height = 600;
  cam.fx = 700.0;
  cam.fy = 700.0;
  cam.cx = 400.0;
  cam.cy = 300.0;

  CharucoBoardConfig cfg{};
  BoardPose pose{};
  pose.tz_m = 0.48;

  const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
  const int stride = cam.width + 64;
  std::vector<uint8_t> strided(static_cast<size_t>(stride * cam.height), 99u);
  for (int y = 0; y < cam.height; ++y) {
    std::copy_n(scene.gray.data() + y * cam.width, cam.width,
                strided.data() + y * stride);
  }

  const auto packed_res =
      DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
  const auto strided_res =
      DetectCharucoBoard(strided, cam.width, cam.height, cfg, stride);
  ASSERT_TRUE(packed_res.found);
  ASSERT_TRUE(strided_res.found);
  ASSERT_EQ(packed_res.corners.size(), strided_res.corners.size());
  for (size_t i = 0; i < packed_res.corners.size(); ++i) {
    EXPECT_EQ(packed_res.corners[i].corner_id, strided_res.corners[i].corner_id);
    EXPECT_DOUBLE_EQ(packed_res.corners[i].img_u_px,
                     strided_res.corners[i].img_u_px);
    EXPECT_DOUBLE_EQ(packed_res.corners[i].img_v_px,
                     strided_res.corners[i].img_v_px);
  }
}

TEST(CharucoDetectorTest, FailClosedOnNegativeAndInvalidCases) {
  constexpr int kW = 640;
  constexpr int kH = 480;
  CharucoBoardConfig cfg{};

  // 1. Blank black / gray / white frames.
  for (const uint8_t fill : std::array<uint8_t, 3>{0u, 128u, 255u}) {
    std::vector<uint8_t> blank(static_cast<size_t>(kW * kH), fill);
    const auto res = DetectCharucoBoard(blank, kW, kH, cfg);
    EXPECT_FALSE(res.found);
    EXPECT_TRUE(res.corners.empty());
  }

  // 2. High-entropy deterministic noise frame.
  {
    std::vector<uint8_t> noise(static_cast<size_t>(kW * kH), 0u);
    uint32_t state = 0x12345678u;
    for (uint8_t& px : noise) {
      state = state * 1664525u + 1013904223u;
      px = static_cast<uint8_t>(state >> 24);
    }
    const auto res = DetectCharucoBoard(noise, kW, kH, cfg);
    EXPECT_FALSE(res.found);
    EXPECT_TRUE(res.corners.empty());
  }

  // 3. Wrong dictionary fails closed.
  {
    SyntheticCamera cam{};
    cam.width = 800;
    cam.height = 600;
    cam.fx = 700.0;
    cam.fy = 700.0;
    cam.cx = 400.0;
    cam.cy = 300.0;
    BoardPose pose{};
    pose.tz_m = 0.48;
    const auto scene = RenderSyntheticCharuco(cam, cfg, pose);

    for (const ArucoDictionaryId wrong_dict :
         {ArucoDictionaryId::k4x4_50, ArucoDictionaryId::k6x6_250,
          ArucoDictionaryId::kAprilTag36h11}) {
      CharucoBoardConfig wrong_cfg = cfg;
      wrong_cfg.dictionary = wrong_dict;
      const auto res =
          DetectCharucoBoard(scene.gray, cam.width, cam.height, wrong_cfg);
      EXPECT_FALSE(res.found)
          << "wrong dict=" << ArucoDictionaryIdToString(wrong_dict);
    }

    // Wrong board dimensions (e.g. 7x6 configured for a 9x6 printed board)
    // must fail closed rather than returning shifted corner coordinates.
    CharucoBoardConfig wrong_dims = cfg;
    wrong_dims.squares_x = 7;
    EXPECT_FALSE(
        DetectCharucoBoard(scene.gray, cam.width, cam.height, wrong_dims)
            .found);
  }

  // 4. Fewer than 6 visible corners (board mostly outside frame -> only 1
  // marker / <= 4 corners visible) fails closed.
  {
    SyntheticCamera cam{};
    cam.width = 800;
    cam.height = 600;
    cam.fx = 700.0;
    cam.fy = 700.0;
    cam.cx = 400.0;
    cam.cy = 300.0;
    BoardPose pose{};
    pose.tx_m = 0.30;  // Only tiny corner slice of board stays inside frame
    pose.ty_m = 0.21;
    pose.tz_m = 0.45;
    const auto scene = RenderSyntheticCharuco(cam, cfg, pose);
    const auto res =
        DetectCharucoBoard(scene.gray, cam.width, cam.height, cfg);
    EXPECT_FALSE(res.found);
    EXPECT_TRUE(res.corners.empty());
  }

  // 5. Invalid config / dimensions / truncated buffer / bad stride fail closed.
  {
    std::vector<uint8_t> buf(static_cast<size_t>(kW * kH), 128u);
    CharucoBoardConfig bad_cfg = cfg;
    bad_cfg.squares_x = 2;
    EXPECT_FALSE(DetectCharucoBoard(buf, kW, kH, bad_cfg).found);

    EXPECT_FALSE(DetectCharucoBoard(buf, 16, 16, cfg).found);
    EXPECT_FALSE(
        DetectCharucoBoard(std::span<const uint8_t>(buf.data(), 100), kW, kH,
                           cfg)
            .found);
    EXPECT_FALSE(DetectCharucoBoard(buf, kW, kH, cfg, kW - 1).found);
  }
}

}  // namespace
}  // namespace vision
