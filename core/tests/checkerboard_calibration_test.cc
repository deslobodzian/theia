#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "core/calibration_session.hpp"
#include "core/checkerboard_detector.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {
namespace {

struct RenderOptions {
  int inner_cols{kDefaultCheckerboardCols};
  int inner_rows{kDefaultCheckerboardRows};
  double square_size_m{kDefaultCheckerboardSquareSizeM};
  double black_level{26.0};
  double white_level{232.0};
  double background_level{96.0};
  // Linear illumination multiplier across X (left -> right) and Y (top -> bottom).
  double illum_x0{1.0};
  double illum_x1{1.0};
  double illum_y0{1.0};
  double illum_y1{1.0};
  double noise_sigma{0.0};
  uint32_t noise_seed{42};
  // Optional optical defocus Gaussian blur sigma (pixels).
  double blur_sigma_px{0.0};
  uint32_t stride_padding_bytes{0};
  // Optional occlusion rectangle in image pixels [u0, v0, u1, v1].
  bool occlude{false};
  std::array<double, 4> occlude_rect_px{0.0, 0.0, 0.0, 0.0};
  uint8_t occlude_gray{128};
};

struct RenderedCheckerboard {
  std::vector<uint8_t> pixels;
  uint32_t width{0};
  uint32_t height{0};
  uint32_t stride_bytes{0};
  // Exact ground-truth inner corners in canonical order for the given pose
  // (row-major r * inner_cols + c matching (c * sq, r * sq, 0)).
  std::vector<std::array<double, 2>> gt_corners_px;
};

// Builds a board-to-camera SE(3) pose from Euler angles (rx, ry, rz in rad)
// and camera-frame translation of the board center (tx, ty, tz in meters).
gpu_apriltags::SE3 MakeBoardPose(int inner_cols, int inner_rows,
                                 double square_size_m, double rx_rad,
                                 double ry_rad, double rz_rad, double tx_m,
                                 double ty_m, double tz_m) {
  const double cx = std::cos(rx_rad), sx = std::sin(rx_rad);
  const double cy = std::cos(ry_rad), sy = std::sin(ry_rad);
  const double cz = std::cos(rz_rad), sz = std::sin(rz_rad);
  const gpu_apriltags::Mat3 Rx = {1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx};
  const gpu_apriltags::Mat3 Ry = {cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy};
  const gpu_apriltags::Mat3 Rz = {cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0};
  const gpu_apriltags::Mat3 R =
      gpu_apriltags::mat3_mul(Rz, gpu_apriltags::mat3_mul(Ry, Rx));

  // Place board center at (tx, ty, tz) in camera frame so rotations pivot around
  // the middle of the checkerboard.
  const double half_w = 0.5 * static_cast<double>(inner_cols - 1) * square_size_m;
  const double half_h = 0.5 * static_cast<double>(inner_rows - 1) * square_size_m;
  const gpu_apriltags::Vec3 center_rot =
      gpu_apriltags::mat3_vec(R, {half_w, half_h, 0.0});

  gpu_apriltags::SE3 T;
  T.R = R;
  T.t = {tx_m - center_rot[0], ty_m - center_rot[1], tz_m - center_rot[2]};
  return T;
}

// Anti-aliased ray-cast synthetic checkerboard renderer supporting arbitrary
// CameraModel (Pinhole, Brown-Conrady, Kannala-Brandt fisheye), 3D SE3 pose,
// uneven illumination gradients, pixel noise, stride padding, and occlusion.
RenderedCheckerboard RenderDistortedCheckerboard(
    const gpu_apriltags::CameraModel& cam, const gpu_apriltags::SE3& T_cam_board,
    const RenderOptions& opt) {
  RenderedCheckerboard out;
  out.width = static_cast<uint32_t>(cam.width);
  out.height = static_cast<uint32_t>(cam.height);
  out.stride_bytes = out.width + opt.stride_padding_bytes;
  out.pixels.assign(static_cast<size_t>(out.stride_bytes) * out.height, 0xAAu);

  const double sq = opt.square_size_m;
  const double board_min_x = -sq;
  const double board_max_x = static_cast<double>(opt.inner_cols) * sq;
  const double board_min_y = -sq;
  const double board_max_y = static_cast<double>(opt.inner_rows) * sq;
  const double paper_margin = 0.85 * sq;
  const double paper_min_x = board_min_x - paper_margin;
  const double paper_max_x = board_max_x + paper_margin;
  const double paper_min_y = board_min_y - paper_margin;
  const double paper_max_y = board_max_y + paper_margin;

  // Ground-truth inner corners at (c * sq, r * sq, 0).
  out.gt_corners_px.reserve(
      static_cast<size_t>(opt.inner_cols * opt.inner_rows));
  for (int r = 0; r < opt.inner_rows; ++r) {
    for (int c = 0; c < opt.inner_cols; ++c) {
      const gpu_apriltags::Vec3 pc = T_cam_board.transform_point(
          {static_cast<double>(c) * sq, static_cast<double>(r) * sq, 0.0});
      const auto pr = cam.project(pc);
      out.gt_corners_px.push_back({pr.u, pr.v});
    }
  }

  // Project dense perimeter points of the paper sheet to compute tight pixel ROI.
  int u_lo = cam.width;
  int u_hi = -1;
  int v_lo = cam.height;
  int v_hi = -1;
  constexpr int kRoiSamples = 20;
  for (int i = 0; i <= kRoiSamples; ++i) {
    const double t = static_cast<double>(i) / kRoiSamples;
    const std::array<std::array<double, 2>, 4> perim = {{
        {paper_min_x + t * (paper_max_x - paper_min_x), paper_min_y},
        {paper_min_x + t * (paper_max_x - paper_min_x), paper_max_y},
        {paper_min_x, paper_min_y + t * (paper_max_y - paper_min_y)},
        {paper_max_x, paper_min_y + t * (paper_max_y - paper_min_y)},
    }};
    for (const auto& pt : perim) {
      const auto pr =
          cam.project(T_cam_board.transform_point({pt[0], pt[1], 0.0}));
      if (pr.valid) {
        u_lo = std::min(u_lo, static_cast<int>(std::floor(pr.u)) - 4);
        u_hi = std::max(u_hi, static_cast<int>(std::ceil(pr.u)) + 4);
        v_lo = std::min(v_lo, static_cast<int>(std::floor(pr.v)) - 4);
        v_hi = std::max(v_hi, static_cast<int>(std::ceil(pr.v)) + 4);
      }
    }
  }
  u_lo = std::clamp(u_lo, 0, cam.width - 1);
  u_hi = std::clamp(u_hi, 0, cam.width - 1);
  v_lo = std::clamp(v_lo, 0, cam.height - 1);
  v_hi = std::clamp(v_hi, 0, cam.height - 1);

  const gpu_apriltags::Vec3 r1 = {T_cam_board.R[0], T_cam_board.R[3],
                                  T_cam_board.R[6]};
  const gpu_apriltags::Vec3 r2 = {T_cam_board.R[1], T_cam_board.R[4],
                                  T_cam_board.R[7]};
  const gpu_apriltags::Vec3 n_cam = {T_cam_board.R[2], T_cam_board.R[5],
                                     T_cam_board.R[8]};
  const double plane_rhs = n_cam[0] * T_cam_board.t[0] +
                           n_cam[1] * T_cam_board.t[1] +
                           n_cam[2] * T_cam_board.t[2];

  // Unproject ROI pixel centers to board coordinates (bx, by).
  const int roi_w = (u_hi >= u_lo) ? (u_hi - u_lo + 1) : 0;
  const int roi_h = (v_hi >= v_lo) ? (v_hi - v_lo + 1) : 0;
  std::vector<double> bx_grid(static_cast<size_t>(roi_w * roi_h),
                              std::numeric_limits<double>::quiet_NaN());
  std::vector<double> by_grid(static_cast<size_t>(roi_w * roi_h),
                              std::numeric_limits<double>::quiet_NaN());

  for (int v = v_lo; v <= v_hi; ++v) {
    for (int u = u_lo; u <= u_hi; ++u) {
      const auto ray = cam.unproject(static_cast<double>(u),
                                     static_cast<double>(v), 25, 1e-11);
      const double denom =
          n_cam[0] * ray[0] + n_cam[1] * ray[1] + n_cam[2] * ray[2];
      if (std::abs(denom) < 1e-9) continue;
      const double s_ray = plane_rhs / denom;
      if (!(s_ray > 1e-4)) continue;
      const double px = s_ray * ray[0] - T_cam_board.t[0];
      const double py = s_ray * ray[1] - T_cam_board.t[1];
      const double pz = s_ray * ray[2] - T_cam_board.t[2];
      const double bx = r1[0] * px + r1[1] * py + r1[2] * pz;
      const double by = r2[0] * px + r2[1] * py + r2[2] * pz;
      const size_t idx =
          static_cast<size_t>((v - v_lo) * roi_w + (u - u_lo));
      bx_grid[idx] = bx;
      by_grid[idx] = by;
    }
  }

  auto eval_reflectance = [&](double bx, double by) -> double {
    if (bx < paper_min_x || bx > paper_max_x || by < paper_min_y ||
        by > paper_max_y) {
      return opt.background_level;
    }
    if (bx < board_min_x || bx > board_max_x || by < board_min_y ||
        by > board_max_y) {
      return opt.white_level;
    }
    const int ix = static_cast<int>(std::floor(bx / sq));
    const int iy = static_cast<int>(std::floor(by / sq));
    return (((ix + iy) & 1) == 0) ? opt.black_level : opt.white_level;
  };

  std::mt19937 rng(opt.noise_seed);
  std::normal_distribution<double> noise_dist(
      0.0, opt.noise_sigma > 0.0 ? opt.noise_sigma : 1.0);

  constexpr int kSuperSamples = 4;
  for (int v = 0; v < cam.height; ++v) {
    uint8_t* row = out.pixels.data() + static_cast<size_t>(v) * out.stride_bytes;
    const double fy_illum =
        opt.illum_y0 + (opt.illum_y1 - opt.illum_y0) *
                           (static_cast<double>(v) /
                            std::max(1, cam.height - 1));
    for (int u = 0; u < cam.width; ++u) {
      double val = opt.background_level;
      if (u >= u_lo && u <= u_hi && v >= v_lo && v <= v_hi) {
        const int ru = u - u_lo;
        const int rv = v - v_lo;
        const size_t idx = static_cast<size_t>(rv * roi_w + ru);
        const double bx0 = bx_grid[idx];
        const double by0 = by_grid[idx];
        if (std::isfinite(bx0) && std::isfinite(by0)) {
          // Local 2x2 Jacobian of (bx, by) wrt (u, v) for exact 4x4 subpixel AA.
          const int ru_m = std::max(0, ru - 1);
          const int ru_p = std::min(roi_w - 1, ru + 1);
          const int rv_m = std::max(0, rv - 1);
          const int rv_p = std::min(roi_h - 1, rv + 1);
          const double inv_du =
              (ru_p > ru_m) ? (1.0 / static_cast<double>(ru_p - ru_m)) : 0.0;
          const double inv_dv =
              (rv_p > rv_m) ? (1.0 / static_cast<double>(rv_p - rv_m)) : 0.0;

          const size_t idx_xm = static_cast<size_t>(rv * roi_w + ru_m);
          const size_t idx_xp = static_cast<size_t>(rv * roi_w + ru_p);
          const size_t idx_ym = static_cast<size_t>(rv_m * roi_w + ru);
          const size_t idx_yp = static_cast<size_t>(rv_p * roi_w + ru);

          const double dbx_du =
              (std::isfinite(bx_grid[idx_xp]) && std::isfinite(bx_grid[idx_xm]))
                  ? (bx_grid[idx_xp] - bx_grid[idx_xm]) * inv_du
                  : 0.0;
          const double dby_du =
              (std::isfinite(by_grid[idx_xp]) && std::isfinite(by_grid[idx_xm]))
                  ? (by_grid[idx_xp] - by_grid[idx_xm]) * inv_du
                  : 0.0;
          const double dbx_dv =
              (std::isfinite(bx_grid[idx_yp]) && std::isfinite(bx_grid[idx_ym]))
                  ? (bx_grid[idx_yp] - bx_grid[idx_ym]) * inv_dv
                  : 0.0;
          const double dby_dv =
              (std::isfinite(by_grid[idx_yp]) && std::isfinite(by_grid[idx_ym]))
                  ? (by_grid[idx_yp] - by_grid[idx_ym]) * inv_dv
                  : 0.0;

          double acc = 0.0;
          for (int sy = 0; sy < kSuperSamples; ++sy) {
            const double dv =
                -0.5 + (static_cast<double>(sy) + 0.5) / kSuperSamples;
            for (int sx = 0; sx < kSuperSamples; ++sx) {
              const double du =
                  -0.5 + (static_cast<double>(sx) + 0.5) / kSuperSamples;
              acc += eval_reflectance(bx0 + du * dbx_du + dv * dbx_dv,
                                      by0 + du * dby_du + dv * dby_dv);
            }
          }
          val = acc / static_cast<double>(kSuperSamples * kSuperSamples);
        }
      }

      const double fx_illum =
          opt.illum_x0 + (opt.illum_x1 - opt.illum_x0) *
                             (static_cast<double>(u) /
                              std::max(1, cam.width - 1));
      val *= fx_illum * fy_illum;
      if (opt.noise_sigma > 0.0) val += noise_dist(rng);

      if (opt.occlude && u >= opt.occlude_rect_px[0] &&
          u <= opt.occlude_rect_px[2] && v >= opt.occlude_rect_px[1] &&
          v <= opt.occlude_rect_px[3]) {
        row[u] = opt.occlude_gray;
      } else {
        row[u] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }

  // Optional optical defocus Gaussian blur (applied before occlusion/noise or
  // across the rendered sensor image to simulate real webcam focus blur).
  if (opt.blur_sigma_px > 0.1) {
    const int r = std::clamp(
        static_cast<int>(std::ceil(2.5 * opt.blur_sigma_px)), 1, 8);
    std::vector<double> kern(static_cast<size_t>(2 * r + 1), 0.0);
    double ksum = 0.0;
    for (int i = -r; i <= r; ++i) {
      kern[static_cast<size_t>(i + r)] =
          std::exp(-0.5 * static_cast<double>(i * i) /
                   (opt.blur_sigma_px * opt.blur_sigma_px));
      ksum += kern[static_cast<size_t>(i + r)];
    }
    for (double& k : kern) k /= ksum;

    std::vector<double> tmp(static_cast<size_t>(cam.width * cam.height), 0.0);
    for (int v = 0; v < cam.height; ++v) {
      const uint8_t* srow =
          out.pixels.data() + static_cast<size_t>(v) * out.stride_bytes;
      for (int u = 0; u < cam.width; ++u) {
        double acc = 0.0;
        for (int k = -r; k <= r; ++k) {
          const int su = std::clamp(u + k, 0, cam.width - 1);
          acc += kern[static_cast<size_t>(k + r)] * static_cast<double>(srow[su]);
        }
        tmp[static_cast<size_t>(v * cam.width + u)] = acc;
      }
    }
    for (int v = 0; v < cam.height; ++v) {
      uint8_t* drow =
          out.pixels.data() + static_cast<size_t>(v) * out.stride_bytes;
      for (int u = 0; u < cam.width; ++u) {
        double acc = 0.0;
        for (int k = -r; k <= r; ++k) {
          const int sv = std::clamp(v + k, 0, cam.height - 1);
          acc += kern[static_cast<size_t>(k + r)] *
                 tmp[static_cast<size_t>(sv * cam.width + u)];
        }
        drow[u] = static_cast<uint8_t>(std::clamp(std::lround(acc), 0L, 255L));
      }
    }
  }
  return out;
}

// Computes best mean & max corner error against ground truth (allowing the
// valid shape-preserving rigid grid symmetries when a board is rotated 180 deg
// or square-rotated 90 deg, while verifying right-handed canonical ordering).
void MeasureCornerErrors(const CheckerboardDetectionResult& det,
                         const std::vector<std::array<double, 2>>& gt_px,
                         double* out_mean_px, double* out_max_px) {
  ASSERT_TRUE(det.found);
  ASSERT_EQ(det.corners_px.size(), gt_px.size());
  const int R = det.rows;
  const int C = det.cols;

  auto eval_transform = [&](int mode) {
    double sum = 0.0;
    double mx = 0.0;
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        int gr = r;
        int gc = c;
        if (mode == 1) {
          gr = R - 1 - r;
          gc = C - 1 - c;
        } else if (mode == 2 && R == C) {
          gr = R - 1 - c;
          gc = r;
        } else if (mode == 3 && R == C) {
          gr = c;
          gc = C - 1 - r;
        }
        const auto& p = det.corners_px[static_cast<size_t>(r * C + c)];
        const auto& g = gt_px[static_cast<size_t>(gr * C + gc)];
        const double e = std::hypot(p[0] - g[0], p[1] - g[1]);
        sum += e;
        mx = std::max(mx, e);
      }
    }
    return std::pair<double, double>{sum / static_cast<double>(gt_px.size()), mx};
  };

  const int num_modes = (R == C) ? 4 : 2;
  double best_mean = std::numeric_limits<double>::infinity();
  double best_max = std::numeric_limits<double>::infinity();
  for (int m = 0; m < num_modes; ++m) {
    const auto [mn, mx] = eval_transform(m);
    if (mn < best_mean) {
      best_mean = mn;
      best_max = mx;
    }
  }
  *out_mean_px = best_mean;
  *out_max_px = best_max;
}

void ExpectRightHandedCanonical(const CheckerboardDetectionResult& det) {
  ASSERT_TRUE(det.found);
  const int R = det.rows;
  const int C = det.cols;
  double ucx = 0.0, ucy = 0.0, urx = 0.0, ury = 0.0;
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C - 1; ++c) {
      const auto& p0 = det.corners_px[static_cast<size_t>(r * C + c)];
      const auto& p1 = det.corners_px[static_cast<size_t>(r * C + c + 1)];
      ucx += p1[0] - p0[0];
      ucy += p1[1] - p0[1];
    }
  }
  for (int r = 0; r < R - 1; ++r) {
    for (int c = 0; c < C; ++c) {
      const auto& p0 = det.corners_px[static_cast<size_t>(r * C + c)];
      const auto& p1 = det.corners_px[static_cast<size_t>((r + 1) * C + c)];
      urx += p1[0] - p0[0];
      ury += p1[1] - p0[1];
    }
  }
  EXPECT_GT(ucx * ury - ucy * urx, 0.0) << "corners must be right-handed";
}

TEST(CheckerboardDetectorTest, CleanRotatedTiltedAndStridedAccuracy) {
  constexpr double kDegToRad = std::numbers::pi / 180.0;
  const auto cam640 =
      gpu_apriltags::CameraModel::make_pinhole(560.0, 560.0, 320.0, 240.0, 640, 480);
  const auto cam1280 = gpu_apriltags::CameraModel::make_pinhole(
      1050.0, 1050.0, 640.0, 360.0, 1280, 720);

  struct Case {
    std::string label;
    gpu_apriltags::CameraModel cam;
    double rx_deg;
    double ry_deg;
    double rz_deg;
    double tx_m;
    double ty_m;
    double tz_m;
    uint32_t stride_pad;
  };

  const std::vector<Case> cases = {
      {"upright_640", cam640, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0},
      {"rot90_640", cam640, 0.0, 0.0, 90.0, 0.0, 0.0, 0.65, 0},
      {"rot180_640", cam640, 0.0, 0.0, 180.0, 0.0, 0.0, 0.55, 0},
      {"roll37_strided_640", cam640, 10.0, -12.0, 37.0, 0.02, -0.01, 0.60, 37},
      {"tilt42_yaw20_640", cam640, 42.0, 20.0, 8.0, 0.0, 0.0, 0.58, 0},
      {"tilt50_steep_640", cam640, 50.0, 12.0, -6.0, 0.0, 0.0, 0.55, 0},
      {"hd_1280_pyramid_tilted", cam1280, -35.0, 28.0, -15.0, 0.03, -0.02, 0.72, 16},
  };

  for (const auto& tc : cases) {
    RenderOptions ropt;
    ropt.stride_padding_bytes = tc.stride_pad;
    const auto T = MakeBoardPose(
        ropt.inner_cols, ropt.inner_rows, ropt.square_size_m,
        tc.rx_deg * kDegToRad, tc.ry_deg * kDegToRad, tc.rz_deg * kDegToRad,
        tc.tx_m, tc.ty_m, tc.tz_m);
    const auto rendered = RenderDistortedCheckerboard(tc.cam, T, ropt);
    const auto det = DetectCheckerboard(rendered.pixels, rendered.width,
                                        rendered.height, ropt.inner_cols,
                                        ropt.inner_rows, rendered.stride_bytes);
    ASSERT_TRUE(det.found) << tc.label << " failed: " << det.reason;
    EXPECT_EQ(det.cols, ropt.inner_cols) << tc.label;
    EXPECT_EQ(det.rows, ropt.inner_rows) << tc.label;
    ExpectRightHandedCanonical(det);

    // For 0 deg and 180 deg, verify +col points roughly +X and +row roughly +Y.
    if (tc.label == "upright_640" || tc.label == "rot180_640") {
      const auto& p00 = det.corners_px[0];
      const auto& p01 = det.corners_px[1];
      const auto& p10 = det.corners_px[static_cast<size_t>(det.cols)];
      EXPECT_GT(p01[0] - p00[0], 0.0) << tc.label;
      EXPECT_GT(p10[1] - p00[1], 0.0) << tc.label;
    }

    double mean_err = 0.0;
    double max_err = 0.0;
    MeasureCornerErrors(det, rendered.gt_corners_px, &mean_err, &max_err);
    EXPECT_LT(mean_err, 0.12)
        << tc.label << " mean_err=" << mean_err << " max_err=" << max_err;
    EXPECT_LT(max_err, 0.30)
        << tc.label << " mean_err=" << mean_err << " max_err=" << max_err;
  }
}

TEST(CheckerboardDetectorTest, DistortionFisheyeGradientAndNoiseAccuracy) {
  constexpr double kDegToRad = std::numbers::pi / 180.0;

  // Strong Brown-Conrady barrel distortion + strong illumination gradient + noise.
  {
    const auto cam_bc = gpu_apriltags::CameraModel::make_brown_conrady(
        500.0, 502.0, 318.0, 244.0, 640, 480, -0.34, 0.14, 0.002, -0.001, -0.03);
    RenderOptions ropt;
    ropt.illum_x0 = 0.38;
    ropt.illum_x1 = 1.05;
    ropt.illum_y0 = 0.85;
    ropt.illum_y1 = 1.05;
    ropt.noise_sigma = 4.0;
    ropt.noise_seed = 101;
    const auto T = MakeBoardPose(ropt.inner_cols, ropt.inner_rows,
                                 ropt.square_size_m, 26.0 * kDegToRad,
                                 -24.0 * kDegToRad, 12.0 * kDegToRad, 0.01,
                                 -0.01, 0.44);
    const auto rendered = RenderDistortedCheckerboard(cam_bc, T, ropt);
    const auto det = DetectCheckerboard(rendered.pixels, rendered.width,
                                        rendered.height, ropt.inner_cols,
                                        ropt.inner_rows);
    ASSERT_TRUE(det.found) << "Brown-Conrady failed: " << det.reason;
    ExpectRightHandedCanonical(det);
    double mean_err = 0.0, max_err = 0.0;
    MeasureCornerErrors(det, rendered.gt_corners_px, &mean_err, &max_err);
    EXPECT_LT(mean_err, 0.15)
        << "Brown-Conrady mean_err=" << mean_err << " max_err=" << max_err;
  }

  // Wide-angle Kannala-Brandt fisheye (1280x720) + strong tilt + gradient + noise.
  {
    const auto cam_kb = gpu_apriltags::CameraModel::make_kannala_brandt(
        460.0, 462.0, 640.0, 360.0, 1280, 720, 0.06, -0.02, 0.004, -0.001);
    RenderOptions ropt;
    ropt.illum_x0 = 1.05;
    ropt.illum_x1 = 0.42;
    ropt.illum_y0 = 0.70;
    ropt.illum_y1 = 1.08;
    ropt.noise_sigma = 3.5;
    ropt.noise_seed = 202;
    const auto T = MakeBoardPose(ropt.inner_cols, ropt.inner_rows,
                                 ropt.square_size_m, -28.0 * kDegToRad,
                                 22.0 * kDegToRad, -14.0 * kDegToRad, 0.05,
                                 0.03, 0.30);
    const auto rendered = RenderDistortedCheckerboard(cam_kb, T, ropt);
    const auto det = DetectCheckerboard(rendered.pixels, rendered.width,
                                        rendered.height, ropt.inner_cols,
                                        ropt.inner_rows);
    ASSERT_TRUE(det.found) << "Kannala-Brandt fisheye failed: " << det.reason;
    ExpectRightHandedCanonical(det);
    double mean_err = 0.0, max_err = 0.0;
    MeasureCornerErrors(det, rendered.gt_corners_px, &mean_err, &max_err);
    EXPECT_LT(mean_err, 0.15)
        << "Kannala-Brandt mean_err=" << mean_err << " max_err=" << max_err;
  }

  // Real-room low-contrast + lens defocus blur + strong lighting gradient + noise.
  {
    const auto cam_blur = gpu_apriltags::CameraModel::make_brown_conrady(
        560.0, 560.0, 320.0, 240.0, 640, 480, -0.22, 0.06, 0.0, 0.0, 0.0);
    RenderOptions ropt;
    ropt.black_level = 68.0;
    ropt.white_level = 164.0;
    ropt.illum_x0 = 0.55;
    ropt.illum_x1 = 1.15;
    ropt.blur_sigma_px = 1.4;
    ropt.noise_sigma = 4.5;
    ropt.noise_seed = 303;
    const auto T = MakeBoardPose(ropt.inner_cols, ropt.inner_rows,
                                 ropt.square_size_m, 25.0 * kDegToRad,
                                 -20.0 * kDegToRad, 15.0 * kDegToRad, 0.0, 0.0,
                                 0.50);
    const auto rendered = RenderDistortedCheckerboard(cam_blur, T, ropt);
    const auto det = DetectCheckerboard(rendered.pixels, rendered.width,
                                        rendered.height, ropt.inner_cols,
                                        ropt.inner_rows);
    ASSERT_TRUE(det.found) << "Low-contrast defocused failed: " << det.reason;
    ExpectRightHandedCanonical(det);
    double mean_err = 0.0, max_err = 0.0;
    MeasureCornerErrors(det, rendered.gt_corners_px, &mean_err, &max_err);
    EXPECT_LT(mean_err, 0.15)
        << "Low-contrast defocused mean_err=" << mean_err
        << " max_err=" << max_err;
  }

  // Dim checkerboard surrounded by high-contrast synthetic clutter (checker-like
  // false 2x2 patches & rectangles outside the board) so the seed loop must
  // skip stronger clutter corners and still recover the true board accurately.
  {
    const auto cam_clutter = gpu_apriltags::CameraModel::make_pinhole(
        960.0, 960.0, 640.0, 360.0, 1280, 720);
    RenderOptions ropt;
    ropt.black_level = 70.0;
    ropt.white_level = 150.0;
    ropt.noise_sigma = 2.0;
    ropt.noise_seed = 404;
    const auto T = MakeBoardPose(ropt.inner_cols, ropt.inner_rows,
                                 ropt.square_size_m, 12.0 * kDegToRad,
                                 -14.0 * kDegToRad, 5.0 * kDegToRad, 0.08, 0.02,
                                 0.85);
    auto rendered = RenderDistortedCheckerboard(cam_clutter, T, ropt);
    // Stamp high-contrast (0 vs 255) 2x2 clutter crosses in the left margin.
    for (int gy = 0; gy < 8; ++gy) {
      for (int gx = 0; gx < 5; ++gx) {
        const int cx = 40 + gx * 55;
        const int cy = 50 + gy * 80;
        for (int dy = -16; dy < 16; ++dy) {
          for (int dx = -16; dx < 16; ++dx) {
            const bool black = ((dx < 0) != (dy < 0));
            rendered.pixels[static_cast<size_t>((cy + dy) * 1280 + (cx + dx))] =
                black ? 0u : 255u;
          }
        }
      }
    }
    const auto det = DetectCheckerboard(rendered.pixels, rendered.width,
                                        rendered.height, ropt.inner_cols,
                                        ropt.inner_rows);
    ASSERT_TRUE(det.found) << "Dim board + bright clutter failed: " << det.reason;
    ExpectRightHandedCanonical(det);
    double mean_err = 0.0, max_err = 0.0;
    MeasureCornerErrors(det, rendered.gt_corners_px, &mean_err, &max_err);
    EXPECT_LT(mean_err, 0.15)
        << "Dim board + clutter mean_err=" << mean_err
        << " max_err=" << max_err;
  }
}

TEST(CheckerboardDetectorTest, SquareAndMinimumDimensionBoards) {
  const auto cam =
      gpu_apriltags::CameraModel::make_pinhole(540.0, 540.0, 320.0, 240.0, 640, 480);
  for (int dim : {kMinCheckerboardDim, 5}) {
    RenderOptions ropt;
    ropt.inner_cols = dim;
    ropt.inner_rows = dim;
    const auto T = MakeBoardPose(dim, dim, ropt.square_size_m, 0.25, -0.20, 0.5,
                                 0.0, 0.0, 0.42);
    const auto rendered = RenderDistortedCheckerboard(cam, T, ropt);
    const auto det = DetectCheckerboard(rendered.pixels, rendered.width,
                                        rendered.height, dim, dim);
    ASSERT_TRUE(det.found) << "dim=" << dim << " failed: " << det.reason;
    EXPECT_EQ(det.cols, dim);
    EXPECT_EQ(det.rows, dim);
    ExpectRightHandedCanonical(det);
    double mean_err = 0.0, max_err = 0.0;
    MeasureCornerErrors(det, rendered.gt_corners_px, &mean_err, &max_err);
    EXPECT_LT(mean_err, 0.12);
  }
}

TEST(CheckerboardDetectorTest, FailClosedNegativeCases) {
  const auto cam =
      gpu_apriltags::CameraModel::make_pinhole(560.0, 560.0, 320.0, 240.0, 640, 480);

  // 1. Blank frames.
  for (uint8_t fill : {uint8_t{0}, uint8_t{128}, uint8_t{255}}) {
    std::vector<uint8_t> blank(640u * 480u, fill);
    const auto det = DetectCheckerboard(blank, 640, 480, 9, 6);
    EXPECT_FALSE(det.found);
    EXPECT_FALSE(det.reason.empty());
  }

  // 2. High-contrast random noise frame.
  {
    std::vector<uint8_t> noise(640u * 480u);
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> dist(0, 255);
    for (uint8_t& px : noise) px = static_cast<uint8_t>(dist(rng));
    const auto det = DetectCheckerboard(noise, 640, 480, 9, 6);
    EXPECT_FALSE(det.found);
  }

  // 3. Single black square on white background (L-corners only, no X-junctions).
  {
    std::vector<uint8_t> square_img(640u * 480u, 230);
    for (int y = 140; y < 340; ++y) {
      for (int x = 220; x < 420; ++x) {
        square_img[static_cast<size_t>(y * 640 + x)] = 20;
      }
    }
    const auto det = DetectCheckerboard(square_img, 640, 480, 4, 4);
    EXPECT_FALSE(det.found);
  }

  // 4. Wrong dimensions (both querying smaller and larger than actual board).
  {
    RenderOptions ropt;
    ropt.inner_cols = 9;
    ropt.inner_rows = 6;
    const auto T = MakeBoardPose(9, 6, ropt.square_size_m, 0.15, -0.1, 0.0, 0.0,
                                 0.0, 0.52);
    const auto rendered = RenderDistortedCheckerboard(cam, T, ropt);
    ASSERT_TRUE(
        DetectCheckerboard(rendered.pixels, 640, 480, 9, 6).found);
    EXPECT_FALSE(
        DetectCheckerboard(rendered.pixels, 640, 480, 7, 5).found)
        << "smaller expected dims must fail closed on 9x6 board";
    EXPECT_FALSE(
        DetectCheckerboard(rendered.pixels, 640, 480, 8, 6).found)
        << "off-by-one expected dims must fail closed on 9x6 board";
    EXPECT_FALSE(
        DetectCheckerboard(rendered.pixels, 640, 480, 10, 6).found)
        << "larger expected dims must fail closed on 9x6 board";
  }

  // 5. Partially occluded board (interior corner covered, and edge corner covered).
  {
    RenderOptions ropt;
    ropt.inner_cols = 9;
    ropt.inner_rows = 6;
    const auto T = MakeBoardPose(9, 6, ropt.square_size_m, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.52);
    const auto clean = RenderDistortedCheckerboard(cam, T, ropt);
    ASSERT_TRUE(DetectCheckerboard(clean.pixels, 640, 480, 9, 6).found);

    // Occlude an interior corner (r=2, c=4).
    const auto& mid_corner = clean.gt_corners_px[2u * 9u + 4u];
    RenderOptions occ_mid = ropt;
    occ_mid.occlude = true;
    occ_mid.occlude_rect_px = {mid_corner[0] - 18.0, mid_corner[1] - 18.0,
                               mid_corner[0] + 18.0, mid_corner[1] + 18.0};
    const auto img_mid = RenderDistortedCheckerboard(cam, T, occ_mid);
    EXPECT_FALSE(DetectCheckerboard(img_mid.pixels, 640, 480, 9, 6).found)
        << "occluded interior corner must fail closed";

    // Occlude a corner of the board (r=0, c=0).
    const auto& edge_corner = clean.gt_corners_px[0];
    RenderOptions occ_edge = ropt;
    occ_edge.occlude = true;
    occ_edge.occlude_rect_px = {edge_corner[0] - 18.0, edge_corner[1] - 18.0,
                                edge_corner[0] + 18.0, edge_corner[1] + 18.0};
    const auto img_edge = RenderDistortedCheckerboard(cam, T, occ_edge);
    EXPECT_FALSE(DetectCheckerboard(img_edge.pixels, 640, 480, 9, 6).found)
        << "occluded border corner must fail closed";
  }

  // 6. Invalid spans, strides, and bounds (including overflow stride).
  {
    std::vector<uint8_t> buf(640u * 480u, 128);
    EXPECT_FALSE(DetectCheckerboard({}, 640, 480, 9, 6).found);
    EXPECT_FALSE(
        DetectCheckerboard(std::span<const uint8_t>(buf.data(), buf.size() - 1),
                           640, 480, 9, 6)
            .found);
    EXPECT_FALSE(DetectCheckerboard(buf, 640, 480, 9, 6, 320).found);
    EXPECT_FALSE(
        DetectCheckerboard(buf, 640, 480, 9, 6,
                           std::numeric_limits<uint32_t>::max())
            .found);
    EXPECT_FALSE(DetectCheckerboard(buf, 16, 16, 9, 6).found);
    EXPECT_FALSE(DetectCheckerboard(buf, 20000, 480, 9, 6).found);
    EXPECT_FALSE(DetectCheckerboard(buf, 640, 480, 2, 6).found);
    EXPECT_FALSE(DetectCheckerboard(buf, 640, 480, 9, 21).found);
  }
}

TEST(CheckerboardDetectorTest, TimingBenchmark1280x720) {
  constexpr double kDegToRad = std::numbers::pi / 180.0;
  const auto cam = gpu_apriltags::CameraModel::make_brown_conrady(
      980.0, 982.0, 640.0, 360.0, 1280, 720, -0.22, 0.08, 0.001, -0.001, -0.01);
  RenderOptions ropt;
  ropt.noise_sigma = 3.0;
  const auto T = MakeBoardPose(ropt.inner_cols, ropt.inner_rows,
                               ropt.square_size_m, 24.0 * kDegToRad,
                               -18.0 * kDegToRad, 11.0 * kDegToRad, 0.02, -0.01,
                               0.62);
  const auto rendered = RenderDistortedCheckerboard(cam, T, ropt);

  // Warmup + timed runs.
  const auto warm = DetectCheckerboard(rendered.pixels, 1280, 720, 9, 6);
  ASSERT_TRUE(warm.found) << warm.reason;

  constexpr int kRuns = 10;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kRuns; ++i) {
    const auto det = DetectCheckerboard(rendered.pixels, 1280, 720, 9, 6);
    ASSERT_TRUE(det.found);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double avg_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / kRuns;
  double mean_err = 0.0, max_err = 0.0;
  MeasureCornerErrors(warm, rendered.gt_corners_px, &mean_err, &max_err);
  std::cout << "[BENCH] 1280x720 distorted checkerboard: avg=" << avg_ms
            << " ms, mean_err=" << mean_err << " px, max_err=" << max_err
            << " px\n";
  EXPECT_LT(mean_err, 0.15);

  // Also verify negative cluttered 1280x720 frame rejects cleanly and quickly.
  std::vector<uint8_t> cluttered(1280u * 720u, 110);
  std::mt19937 rng(9001);
  std::uniform_int_distribution<int> x_dist(0, 1200);
  std::uniform_int_distribution<int> y_dist(0, 640);
  std::uniform_int_distribution<int> sz_dist(8, 70);
  std::uniform_int_distribution<int> val_dist(15, 240);
  for (int i = 0; i < 400; ++i) {
    const int x0 = x_dist(rng);
    const int y0 = y_dist(rng);
    const int w = sz_dist(rng);
    const int h = sz_dist(rng);
    const uint8_t v = static_cast<uint8_t>(val_dist(rng));
    for (int y = y0; y < std::min(720, y0 + h); ++y) {
      for (int x = x0; x < std::min(1280, x0 + w); ++x) {
        cluttered[static_cast<size_t>(y * 1280 + x)] = v;
      }
    }
  }
  const auto tc0 = std::chrono::steady_clock::now();
  const auto neg = DetectCheckerboard(cluttered, 1280, 720, 9, 6);
  const auto tc1 = std::chrono::steady_clock::now();
  const double clutter_ms =
      std::chrono::duration<double, std::milli>(tc1 - tc0).count();
  std::cout << "[BENCH] 1280x720 cluttered negative: " << clutter_ms << " ms\n";
  EXPECT_FALSE(neg.found);
}

struct PoseSpec {
  double rx_deg;
  double ry_deg;
  double rz_deg;
  double tx_m;
  double ty_m;
  double tz_m;
};

// Generates 15 diverse views covering all 3x3 grid cells, near/mid/far scale
// buckets, and >= 6 tilted/skewed views for well-conditioned intrinsic solves.
std::vector<PoseSpec> MakeDiverseCalibrationPoses(double base_z_m,
                                                  double xy_scale) {
  return {
      // Center (mid + flat)
      {0.0, 0.0, 0.0, 0.00, 0.00, base_z_m},
      // Top-left, top-center, top-right
      {18.0, 22.0, 6.0, -0.14 * xy_scale, -0.10 * xy_scale, base_z_m * 1.10},
      {28.0, -6.0, -5.0, 0.00, -0.11 * xy_scale, base_z_m * 1.05},
      {-20.0, -24.0, 8.0, 0.14 * xy_scale, -0.10 * xy_scale, base_z_m * 1.12},
      // Mid-left, mid-right (strong skew)
      {8.0, 34.0, -10.0, -0.15 * xy_scale, 0.01, base_z_m * 1.02},
      {-10.0, -34.0, 12.0, 0.15 * xy_scale, -0.01, base_z_m * 1.02},
      // Bottom-left, bottom-center, bottom-right
      {-26.0, 20.0, -8.0, -0.14 * xy_scale, 0.10 * xy_scale, base_z_m * 1.10},
      {-32.0, 5.0, 4.0, 0.01, 0.11 * xy_scale, base_z_m * 1.05},
      {24.0, -26.0, -12.0, 0.14 * xy_scale, 0.10 * xy_scale, base_z_m * 1.10},
      // Near views (fill >45% of frame, with tilt & roll for distortion)
      {22.0, -18.0, 5.0, -0.03 * xy_scale, 0.02 * xy_scale, base_z_m * 0.70},
      {-24.0, 18.0, -7.0, 0.03 * xy_scale, -0.02 * xy_scale, base_z_m * 0.72},
      {12.0, 28.0, 18.0, 0.00, 0.00, base_z_m * 0.75},
      // Far views (<22% span)
      {14.0, -16.0, -6.0, -0.10 * xy_scale, -0.08 * xy_scale, base_z_m * 1.75},
      {-18.0, 14.0, 9.0, 0.10 * xy_scale, 0.08 * xy_scale, base_z_m * 1.80},
      // Extra center rotated view
      {30.0, 22.0, 25.0, -0.02 * xy_scale, 0.02 * xy_scale, base_z_m * 0.92},
  };
}

TEST(CalibrationSessionCheckerboardTest, EndToEndBrownConradySolveAndApply) {
  constexpr double kDegToRad = std::numbers::pi / 180.0;
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      520.0, 522.0, 316.0, 244.0, 640, 480, -0.26, 0.09, 0.0015, -0.001, -0.02);

  CalibrationSessionOptions opts;
  opts.camera_key = "usb-cam-cb";
  opts.width = 640;
  opts.height = 480;
  opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
  opts.board_type = "checkerboard";
  opts.cols = kDefaultCheckerboardCols;
  opts.rows = kDefaultCheckerboardRows;
  opts.square_size_m = kDefaultCheckerboardSquareSizeM;

  CalibrationSession sess;
  sess.Start(opts);

  // Verify board_spec JSON, checkerboard-appropriate guidance, and empty preview.
  const auto init_status = sess.StatusJson();
  EXPECT_EQ(init_status["board_spec"]["board_type"], "checkerboard");
  EXPECT_EQ(init_status["board_spec"]["name"], "checkerboard_9x6");
  EXPECT_EQ(init_status["board_spec"]["cols"], 9);
  EXPECT_EQ(init_status["board_spec"]["rows"], 6);
  EXPECT_DOUBLE_EQ(init_status["board_spec"]["square_size_m"], 0.024);
  EXPECT_TRUE(init_status["live_preview_corners"].is_array());
  EXPECT_TRUE(init_status["live_preview_corners"].empty());
  EXPECT_NE(sess.guidance().find("checkerboard"), std::string::npos);

  // Blank preview clears detection state.
  std::vector<uint8_t> blank(640u * 480u, 120);
  sess.UpdateLiveCheckerboardPreview(blank, 640, 480);
  EXPECT_FALSE(sess.live_board_detected());
  EXPECT_TRUE(sess.live_preview_corners().empty());

  const auto poses = MakeDiverseCalibrationPoses(/*base_z_m=*/0.46,
                                                 /*xy_scale=*/1.28);
  uint32_t accepted_count = 0;
  RenderedCheckerboard first_frame;
  for (size_t i = 0; i < poses.size(); ++i) {
    RenderOptions ropt;
    ropt.illum_x0 = (i % 2 == 0) ? 0.72 : 1.04;
    ropt.illum_x1 = (i % 2 == 0) ? 1.04 : 0.72;
    ropt.noise_sigma = 1.5;
    ropt.noise_seed = static_cast<uint32_t>(1000 + i);
    const auto T = MakeBoardPose(
        ropt.inner_cols, ropt.inner_rows, ropt.square_size_m,
        poses[i].rx_deg * kDegToRad, poses[i].ry_deg * kDegToRad,
        poses[i].rz_deg * kDegToRad, poses[i].tx_m, poses[i].ty_m,
        poses[i].tz_m);
    const auto rendered = RenderDistortedCheckerboard(true_cam, T, ropt);

    if (i == 0) {
      first_frame = rendered;
      sess.UpdateLiveCheckerboardPreview(rendered.pixels, rendered.width,
                                         rendered.height);
      EXPECT_TRUE(sess.live_board_detected());
      EXPECT_EQ(sess.live_matched_corners(), 54u);
      EXPECT_EQ(sess.live_preview_corners().size(), 54u);
      const auto st = sess.StatusJson();
      EXPECT_EQ(st["live_preview_corners"].size(), 54u);

      // AprilTag UpdateLivePreview must not clobber active checkerboard preview!
      sess.UpdateLivePreview({});
      EXPECT_TRUE(sess.live_board_detected());
      EXPECT_EQ(sess.live_preview_corners().size(), 54u);
    }

    const auto res = sess.AddCheckerboardImageSample(
        rendered.pixels, rendered.width, rendered.height, rendered.stride_bytes,
        static_cast<int64_t>(i + 1) * 100'000'000LL);
    EXPECT_TRUE(res.accepted) << "pose " << i << " rejected: " << res.reason;
    if (res.accepted) ++accepted_count;
  }
  ASSERT_GE(accepted_count, 12u);
  EXPECT_TRUE(sess.ready_to_solve());

  // Duplicate-pose rejection on re-submitted identical frame.
  const auto dup = sess.AddCheckerboardImageSample(
      first_frame.pixels, first_frame.width, first_frame.height);
  EXPECT_FALSE(dup.accepted);
  EXPECT_NE(dup.reason.find("similar"), std::string::npos);

  // Dimension-mismatch rejection.
  std::vector<uint8_t> wrong_sz(320u * 240u, 100);
  const auto bad_dim = sess.AddCheckerboardImageSample(wrong_sz, 320, 240);
  EXPECT_FALSE(bad_dim.accepted);
  EXPECT_NE(bad_dim.reason.find("do not match"), std::string::npos);

  // Solve and verify persistence into CameraConfigEntry.
  CameraConfigEntry cfg;
  cfg.stable_key = "usb-cam-cb";
  const auto solved = sess.Solve(&cfg);
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_EQ(solved.record.quality_label, "Good");
  EXPECT_LT(solved.record.reproj_error_px, 0.25);
  EXPECT_LT(solved.record.held_out_reproj_error_px, 0.25);
  EXPECT_TRUE(solved.applied_to_config);
  EXPECT_TRUE(solved.apply_rejected_reason.empty());
  ASSERT_NE(cfg.FindUsableCalibration(640, 480), nullptr);

  const auto& est = solved.record.camera_model;
  EXPECT_NEAR(est.fx, true_cam.fx, 4.0);
  EXPECT_NEAR(est.fy, true_cam.fy, 4.0);
  EXPECT_NEAR(est.cx, true_cam.cx, 3.0);
  EXPECT_NEAR(est.cy, true_cam.cy, 3.0);
  EXPECT_NEAR(est.k1, true_cam.k1, 0.025);
  EXPECT_NEAR(est.k2, true_cam.k2, 0.04);

  // Also verify TryApplySolveResult works for checkerboard when Solve(nullptr)
  // is followed by deferred application.
  CalibrationSolveResult deferred = sess.Solve(nullptr);
  ASSERT_TRUE(deferred.success);
  EXPECT_FALSE(deferred.applied_to_config);
  CameraConfigEntry cfg2;
  cfg2.stable_key = "usb-cam-cb";
  EXPECT_TRUE(sess.TryApplySolveResult(&deferred, &cfg2));
  EXPECT_TRUE(deferred.applied_to_config);
  EXPECT_NE(cfg2.FindUsableCalibration(640, 480), nullptr);

  // Cancel clears live preview corners.
  sess.Cancel();
  EXPECT_FALSE(sess.live_board_detected());
  EXPECT_TRUE(sess.live_preview_corners().empty());
  EXPECT_TRUE(sess.StatusJson()["live_preview_corners"].empty());
}

TEST(CalibrationSessionCheckerboardTest,
     EndToEndKannalaBrandtFisheyeSolveAndApply) {
  constexpr double kDegToRad = std::numbers::pi / 180.0;
  const auto true_cam = gpu_apriltags::CameraModel::make_kannala_brandt(
      340.0, 342.0, 323.0, 237.0, 640, 480, 0.045, -0.012, 0.002, 0.0);

  CalibrationSessionOptions opts;
  opts.camera_key = "usb-cam-fisheye";
  opts.width = 640;
  opts.height = 480;
  opts.distortion_model = gpu_apriltags::DistortionModel::KannalaBrandt;
  opts.board_type = "checkerboard";
  opts.cols = kDefaultCheckerboardCols;
  opts.rows = kDefaultCheckerboardRows;
  opts.square_size_m = kDefaultCheckerboardSquareSizeM;

  CalibrationSession sess;
  sess.Start(opts);

  const auto poses = MakeDiverseCalibrationPoses(/*base_z_m=*/0.34,
                                                 /*xy_scale=*/0.95);
  uint32_t accepted = 0;
  for (size_t i = 0; i < poses.size(); ++i) {
    RenderOptions ropt;
    ropt.illum_x0 = 0.78;
    ropt.illum_x1 = 1.04;
    ropt.noise_sigma = 1.2;
    ropt.noise_seed = static_cast<uint32_t>(2000 + i);
    const auto T = MakeBoardPose(
        ropt.inner_cols, ropt.inner_rows, ropt.square_size_m,
        poses[i].rx_deg * kDegToRad, poses[i].ry_deg * kDegToRad,
        poses[i].rz_deg * kDegToRad, poses[i].tx_m, poses[i].ty_m,
        poses[i].tz_m);
    const auto rendered = RenderDistortedCheckerboard(true_cam, T, ropt);
    const auto res = sess.AddCheckerboardImageSample(
        rendered.pixels, rendered.width, rendered.height, rendered.stride_bytes,
        static_cast<int64_t>(i + 1) * 100'000'000LL);
    EXPECT_TRUE(res.accepted) << "fisheye pose " << i << ": " << res.reason;
    if (res.accepted) ++accepted;
  }
  ASSERT_GE(accepted, 12u);
  ASSERT_TRUE(sess.ready_to_solve());

  CameraConfigEntry cfg;
  cfg.stable_key = "usb-cam-fisheye";
  const auto solved = sess.Solve(&cfg);
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_EQ(solved.record.quality_label, "Good");
  EXPECT_LT(solved.record.reproj_error_px, 0.25);
  EXPECT_LT(solved.record.held_out_reproj_error_px, 0.25);
  EXPECT_TRUE(solved.applied_to_config);
  EXPECT_NE(cfg.FindUsableCalibration(640, 480), nullptr);

  const auto& est = solved.record.camera_model;
  EXPECT_NEAR(est.fx, true_cam.fx, 4.0);
  EXPECT_NEAR(est.fy, true_cam.fy, 4.0);
  EXPECT_NEAR(est.cx, true_cam.cx, 3.0);
  EXPECT_NEAR(est.cy, true_cam.cy, 3.0);
  EXPECT_NEAR(est.fisheye_k[0], true_cam.fisheye_k[0], 0.025);
}

TEST(CalibrationSessionCheckerboardTest,
     ConcurrentLivePreviewStatusAndLifecycleNoRace) {
  const auto cam =
      gpu_apriltags::CameraModel::make_pinhole(520.0, 520.0, 320.0, 240.0, 640, 480);
  RenderOptions ropt;
  const auto T = MakeBoardPose(ropt.inner_cols, ropt.inner_rows,
                               ropt.square_size_m, 0.2, -0.15, 0.05, 0.0, 0.0,
                               0.52);
  const auto frame = RenderDistortedCheckerboard(cam, T, ropt);
  const std::vector<uint8_t> blank(640u * 480u, 90);

  CalibrationSessionOptions opts;
  opts.camera_key = "tsan-cam";
  opts.width = 640;
  opts.height = 480;
  opts.board_type = "checkerboard";
  opts.cols = 9;
  opts.rows = 6;
  opts.square_size_m = kDefaultCheckerboardSquareSizeM;

  CalibrationSession sess;
  sess.Start(opts);

  std::atomic<bool> stop{false};
  std::thread preview_thread([&]() {
    int iter = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      if ((iter++ & 1) == 0) {
        sess.UpdateLiveCheckerboardPreview(frame.pixels, frame.width,
                                           frame.height);
      } else {
        sess.UpdateLiveCheckerboardPreview(blank, 640, 480);
      }
    }
  });

  std::thread status_thread([&]() {
    for (int i = 0; i < 80; ++i) {
      const auto j = sess.StatusJson();
      EXPECT_TRUE(j.contains("live_preview_corners"));
      const auto pts = sess.live_preview_corners();
      EXPECT_TRUE(pts.empty() || pts.size() == 54u);
      sess.UpdateLivePreview({});
    }
  });

  std::thread lifecycle_thread([&]() {
    for (int i = 0; i < 6; ++i) {
      (void)sess.AddCheckerboardImageSample(frame.pixels, frame.width,
                                            frame.height);
      sess.Cancel();
      sess.Start(opts);
    }
  });

  status_thread.join();
  lifecycle_thread.join();
  stop.store(true, std::memory_order_relaxed);
  preview_thread.join();
}

}  // namespace
}  // namespace vision
