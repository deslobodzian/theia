#include "core/circles_grid_detector.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <vector>

namespace vision {
namespace {

constexpr uint32_t kTestWidthPx = 1280;
constexpr uint32_t kTestHeightPx = 720;
constexpr double kDegToRad = std::numbers::pi / 180.0;
constexpr int kSupersampleDim = 4;
constexpr double kPaperLuma = 235.0;
constexpr double kDotLuma = 25.0;
constexpr double kBackgroundLuma = 140.0;
constexpr double kPaperMarginM = 0.025;
constexpr double kMaxAllowedMeanErrPx = 0.15;

struct Vec3 {
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

struct Mat3 {
  std::array<double, 9> m{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
};

Vec3 MatMul(const Mat3& r, Vec3 v) {
  return {
      r.m[0] * v.x + r.m[1] * v.y + r.m[2] * v.z,
      r.m[3] * v.x + r.m[4] * v.y + r.m[5] * v.z,
      r.m[6] * v.x + r.m[7] * v.y + r.m[8] * v.z,
  };
}

Vec3 MatMulT(const Mat3& r, Vec3 v) {
  return {
      r.m[0] * v.x + r.m[3] * v.y + r.m[6] * v.z,
      r.m[1] * v.x + r.m[4] * v.y + r.m[7] * v.z,
      r.m[2] * v.x + r.m[5] * v.y + r.m[8] * v.z,
  };
}

Mat3 MatMul(const Mat3& a, const Mat3& b) {
  Mat3 out{};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) {
        s += a.m[static_cast<size_t>(row * 3 + k)] *
             b.m[static_cast<size_t>(k * 3 + col)];
      }
      out.m[static_cast<size_t>(row * 3 + col)] = s;
    }
  }
  return out;
}

Mat3 RotX(double rad) {
  const double c = std::cos(rad);
  const double s = std::sin(rad);
  return {{{1, 0, 0, 0, c, -s, 0, s, c}}};
}

Mat3 RotY(double rad) {
  const double c = std::cos(rad);
  const double s = std::sin(rad);
  return {{{c, 0, s, 0, 1, 0, -s, 0, c}}};
}

Mat3 RotZ(double rad) {
  const double c = std::cos(rad);
  const double s = std::sin(rad);
  return {{{c, -s, 0, s, c, 0, 0, 0, 1}}};
}

enum class SyntheticLensModel {
  kPinhole,
  kBrownConrady,
  kKannalaBrandt,
};

struct SyntheticCamera {
  double fx_px{900.0};
  double fy_px{900.0};
  double cx_px{640.0};
  double cy_px{360.0};
  uint32_t width_px{kTestWidthPx};
  uint32_t height_px{kTestHeightPx};
  SyntheticLensModel model{SyntheticLensModel::kPinhole};
  // Brown-Conrady distortion coefficients.
  double k1{0.0};
  double k2{0.0};
  double p1{0.0};
  double p2{0.0};
  double k3{0.0};
  // Kannala-Brandt equidistant fisheye coefficients.
  std::array<double, 4> fisheye_k{0.0, 0.0, 0.0, 0.0};

  bool Project(Vec3 p_cam, double* out_u_px, double* out_v_px) const {
    if (p_cam.z <= 1e-6) {
      return false;
    }
    const double x = p_cam.x / p_cam.z;
    const double y = p_cam.y / p_cam.z;
    const double r2 = x * x + y * y;
    double xd = x;
    double yd = y;

    if (model == SyntheticLensModel::kBrownConrady) {
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
      yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (model == SyntheticLensModel::kKannalaBrandt) {
      const double r = std::sqrt(r2);
      if (r > 1e-12) {
        const double theta = std::atan(r);
        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double theta_d =
            theta * (1.0 + fisheye_k[0] * t2 + fisheye_k[1] * t4 +
                     fisheye_k[2] * t6 + fisheye_k[3] * t8);
        const double scale = theta_d / r;
        xd = x * scale;
        yd = y * scale;
      }
    }

    *out_u_px = fx_px * xd + cx_px;
    *out_v_px = fy_px * yd + cy_px;
    return std::isfinite(*out_u_px) && std::isfinite(*out_v_px);
  }

  // Unprojects pixel (u_px, v_px) into normalized camera ray (x, y, 1).
  bool Unproject(double u_px, double v_px, Vec3* out_ray) const {
    const double xd = (u_px - cx_px) / fx_px;
    const double yd = (v_px - cy_px) / fy_px;
    double x = xd;
    double y = yd;

    if (model == SyntheticLensModel::kBrownConrady) {
      // Iterative fixed-point / damped inversion of Brown-Conrady model.
      constexpr int kUndistortIters = 12;
      for (int iter = 0; iter < kUndistortIters; ++iter) {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        if (std::abs(radial) < 1e-6) {
          return false;
        }
        const double dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        const double dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        x = (xd - dx) / radial;
        y = (yd - dy) / radial;
      }
    } else if (model == SyntheticLensModel::kKannalaBrandt) {
      const double theta_d = std::hypot(xd, yd);
      if (theta_d > 1e-12) {
        // Newton solve for theta from theta_d = theta * (1 + k1*t^2 + ...).
        double theta = theta_d;
        constexpr int kNewtonIters = 10;
        for (int iter = 0; iter < kNewtonIters; ++iter) {
          const double t2 = theta * theta;
          const double t4 = t2 * t2;
          const double t6 = t4 * t2;
          const double t8 = t4 * t4;
          const double f = theta * (1.0 + fisheye_k[0] * t2 + fisheye_k[1] * t4 +
                                    fisheye_k[2] * t6 + fisheye_k[3] * t8) -
                           theta_d;
          const double df = 1.0 + 3.0 * fisheye_k[0] * t2 +
                            5.0 * fisheye_k[1] * t4 + 7.0 * fisheye_k[2] * t6 +
                            9.0 * fisheye_k[3] * t8;
          if (std::abs(df) < 1e-9) {
            return false;
          }
          theta -= f / df;
        }
        if (theta < 0.0 || theta >= 0.49 * std::numbers::pi) {
          return false;
        }
        const double r = std::tan(theta);
        const double scale = r / theta_d;
        x = xd * scale;
        y = yd * scale;
      }
    }

    *out_ray = {x, y, 1.0};
    return std::isfinite(x) && std::isfinite(y);
  }
};

struct RenderOptions {
  int cols{kDefaultCirclesGridCols};
  int rows{kDefaultCirclesGridRows};
  double spacing_m{kDefaultCirclesGridSpacingM};
  double dot_diameter_m{kDefaultCirclesGridDiameterM};
  SyntheticCamera camera{};
  double roll_deg{0.0};
  double pitch_deg{0.0};
  double yaw_deg{0.0};
  double dist_z_m{0.55};
  double shift_x_m{0.0};
  double shift_y_m{0.0};
  double blur_sigma_px{0.0};
  bool uneven_lighting{false};
  double noise_stddev_luma{0.0};
  int occluded_point_index{-1};
  uint32_t stride_bytes{0};
  bool add_clutter{false};
};

struct RenderedScene {
  std::vector<uint8_t> gray;
  uint32_t width_px{0};
  uint32_t height_px{0};
  uint32_t stride_bytes{0};
  std::vector<CirclesGridPoint> gt_points;
};

void ApplyGaussianBlur(std::vector<double>& img, uint32_t width_px,
                       uint32_t height_px, double sigma_px) {
  if (sigma_px <= 0.05) {
    return;
  }
  const int radius = static_cast<int>(std::ceil(3.0 * sigma_px));
  std::vector<double> kernel(static_cast<size_t>(2 * radius + 1), 0.0);
  double ksum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    const double val =
        std::exp(-0.5 * static_cast<double>(i * i) / (sigma_px * sigma_px));
    kernel[static_cast<size_t>(i + radius)] = val;
    ksum += val;
  }
  for (double& v : kernel) {
    v /= ksum;
  }

  const int w = static_cast<int>(width_px);
  const int h = static_cast<int>(height_px);
  std::vector<double> tmp(img.size(), 0.0);

  // Horizontal pass.
  for (int y = 0; y < h; ++y) {
    const size_t row = static_cast<size_t>(y) * width_px;
    for (int x = 0; x < w; ++x) {
      double acc = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = std::clamp(x + k, 0, w - 1);
        acc += kernel[static_cast<size_t>(k + radius)] *
               img[row + static_cast<size_t>(sx)];
      }
      tmp[row + static_cast<size_t>(x)] = acc;
    }
  }
  // Vertical pass.
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      double acc = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = std::clamp(y + k, 0, h - 1);
        acc += kernel[static_cast<size_t>(k + radius)] *
               tmp[static_cast<size_t>(sy) * width_px + static_cast<size_t>(x)];
      }
      img[static_cast<size_t>(y) * width_px + static_cast<size_t>(x)] = acc;
    }
  }
}

RenderedScene RenderAsymmetricCirclesScene(const RenderOptions& opts) {
  RenderedScene scene{};
  scene.width_px = opts.camera.width_px;
  scene.height_px = opts.camera.height_px;
  scene.stride_bytes =
      opts.stride_bytes == 0 ? opts.camera.width_px : opts.stride_bytes;

  const double board_w_m =
      static_cast<double>(2 * (opts.cols - 1) + 1) * opts.spacing_m;
  const double board_h_m = static_cast<double>(opts.rows - 1) * opts.spacing_m;
  const double half_w_m = 0.5 * board_w_m;
  const double half_h_m = 0.5 * board_h_m;
  const double dot_r_m = 0.5 * opts.dot_diameter_m;
  const double dot_r2_m2 = dot_r_m * dot_r_m;

  // Board-to-camera rotation: pitch around X, yaw around Y, roll around Z.
  const Mat3 rot = MatMul(RotZ(opts.roll_deg * kDegToRad),
                          MatMul(RotY(opts.yaw_deg * kDegToRad),
                                 RotX(opts.pitch_deg * kDegToRad)));
  const Vec3 trans{opts.shift_x_m, opts.shift_y_m, opts.dist_z_m};
  const Vec3 plane_normal{rot.m[2], rot.m[5], rot.m[8]};
  const double n_dot_t = plane_normal.x * trans.x + plane_normal.y * trans.y +
                         plane_normal.z * trans.z;

  // Precompute ground-truth board circles and projected centers.
  struct CircleObj {
    double cx_m{0.0};
    double cy_m{0.0};
  };
  std::vector<CircleObj> circles;
  circles.reserve(static_cast<size_t>(opts.cols * opts.rows));
  scene.gt_points.reserve(static_cast<size_t>(opts.cols * opts.rows));

  double min_u_px = static_cast<double>(scene.width_px);
  double max_u_px = 0.0;
  double min_v_px = static_cast<double>(scene.height_px);
  double max_v_px = 0.0;

  for (int r = 0; r < opts.rows; ++r) {
    for (int c = 0; c < opts.cols; ++c) {
      const std::array<double, 2> obj =
          AsymmetricCirclesGridObjectPointM(c, r, opts.spacing_m);
      const Vec3 p_local{obj[0] - half_w_m, obj[1] - half_h_m, 0.0};
      const Vec3 p_rot = MatMul(rot, p_local);
      const Vec3 p_cam{p_rot.x + trans.x, p_rot.y + trans.y, p_rot.z + trans.z};
      double u_px = 0.0;
      double v_px = 0.0;
      const bool ok = opts.camera.Project(p_cam, &u_px, &v_px);
      EXPECT_TRUE(ok);
      scene.gt_points.push_back({obj[0], obj[1], u_px, v_px});
      min_u_px = std::min(min_u_px, u_px);
      max_u_px = std::max(max_u_px, u_px);
      min_v_px = std::min(min_v_px, v_px);
      max_v_px = std::max(max_v_px, v_px);

      const int idx = r * opts.cols + c;
      if (idx != opts.occluded_point_index) {
        circles.push_back({obj[0] - half_w_m, obj[1] - half_h_m});
      }
    }
  }

  // Render floating-point image using exact supersampled ray-plane intersection
  // inside the board bounding box (fast outside).
  const double paper_min_x_m = -half_w_m - kPaperMarginM;
  const double paper_max_x_m = half_w_m + kPaperMarginM;
  const double paper_min_y_m = -half_h_m - kPaperMarginM;
  const double paper_max_y_m = half_h_m + kPaperMarginM;

  auto sample_board_luma = [&](double u_px, double v_px) -> double {
    Vec3 ray{};
    if (!opts.camera.Unproject(u_px, v_px, &ray)) {
      return kBackgroundLuma;
    }
    const double denom = plane_normal.x * ray.x + plane_normal.y * ray.y +
                         plane_normal.z * ray.z;
    if (std::abs(denom) < 1e-9) {
      return kBackgroundLuma;
    }
    const double s = n_dot_t / denom;
    if (s <= 0.0) {
      return kBackgroundLuma;
    }
    const Vec3 p_cam{s * ray.x - trans.x, s * ray.y - trans.y,
                     s * ray.z - trans.z};
    const Vec3 p_board = MatMulT(rot, p_cam);
    if (p_board.x < paper_min_x_m || p_board.x > paper_max_x_m ||
        p_board.y < paper_min_y_m || p_board.y > paper_max_y_m) {
      return kBackgroundLuma;
    }
    for (const CircleObj& cir : circles) {
      const double dx = p_board.x - cir.cx_m;
      const double dy = p_board.y - cir.cy_m;
      if (dx * dx + dy * dy <= dot_r2_m2) {
        return kDotLuma;
      }
    }
    return kPaperLuma;
  };

  std::vector<double> img(
      static_cast<size_t>(scene.width_px) * scene.height_px, kBackgroundLuma);

  constexpr double kBboxPadPx = 120.0;
  const int roi_x0 =
      std::max(0, static_cast<int>(std::floor(min_u_px - kBboxPadPx)));
  const int roi_x1 = std::min(
      static_cast<int>(scene.width_px) - 1,
      static_cast<int>(std::ceil(max_u_px + kBboxPadPx)));
  const int roi_y0 =
      std::max(0, static_cast<int>(std::floor(min_v_px - kBboxPadPx)));
  const int roi_y1 = std::min(
      static_cast<int>(scene.height_px) - 1,
      static_cast<int>(std::ceil(max_v_px + kBboxPadPx)));

  constexpr double kInvSub = 1.0 / static_cast<double>(kSupersampleDim);
  constexpr double kInvSubArea = kInvSub * kInvSub;

  for (int y = roi_y0; y <= roi_y1; ++y) {
    const size_t row_off = static_cast<size_t>(y) * scene.width_px;
    for (int x = roi_x0; x <= roi_x1; ++x) {
      double accum = 0.0;
      for (int sy = 0; sy < kSupersampleDim; ++sy) {
        const double sv = static_cast<double>(y) - 0.5 +
                          (static_cast<double>(sy) + 0.5) * kInvSub;
        for (int sx = 0; sx < kSupersampleDim; ++sx) {
          const double su = static_cast<double>(x) - 0.5 +
                            (static_cast<double>(sx) + 0.5) * kInvSub;
          accum += sample_board_luma(su, sv);
        }
      }
      img[row_off + static_cast<size_t>(x)] = accum * kInvSubArea;
    }
  }

  // Optional clutter: thin scale bar + hollow ring outside the target.
  if (opts.add_clutter) {
    // Thin horizontal scale bar near bottom of frame.
    for (uint32_t y = scene.height_px - 36; y < scene.height_px - 28; ++y) {
      for (uint32_t x = 40; x < 340; ++x) {
        img[static_cast<size_t>(y) * scene.width_px + x] = 20.0;
      }
    }
    // Hollow dark ring on left margin (must be rejected by centroid-darkness & fill checks).
    const double ring_cx = 70.0;
    const double ring_cy = 120.0;
    for (int y = 90; y <= 150; ++y) {
      for (int x = 40; x <= 100; ++x) {
        const double r = std::hypot(x - ring_cx, y - ring_cy);
        if (r >= 13.0 && r <= 18.0) {
          img[static_cast<size_t>(y) * scene.width_px + static_cast<size_t>(x)] =
              20.0;
        }
      }
    }
  }

  if (opts.blur_sigma_px > 0.0) {
    ApplyGaussianBlur(img, scene.width_px, scene.height_px, opts.blur_sigma_px);
  }

  // Optional strong multiplicative illumination gradient + vignetting.
  if (opts.uneven_lighting) {
    const double inv_w = 1.0 / static_cast<double>(scene.width_px);
    const double inv_h = 1.0 / static_cast<double>(scene.height_px);
    for (uint32_t y = 0; y < scene.height_px; ++y) {
      const double ny = static_cast<double>(y) * inv_h;
      const size_t row = static_cast<size_t>(y) * scene.width_px;
      for (uint32_t x = 0; x < scene.width_px; ++x) {
        const double nx = static_cast<double>(x) * inv_w;
        // Steep 3:1 brightness drop across X/Y plus radial falloff.
        const double dx = nx - 0.35;
        const double dy = ny - 0.45;
        const double illum =
            std::clamp(1.08 - 0.62 * nx - 0.14 * ny - 0.20 * (dx * dx + dy * dy),
                       0.30, 1.08);
        img[row + x] *= illum;
      }
    }
  }

  if (opts.noise_stddev_luma > 0.0) {
    std::mt19937 rng(20260411);
    std::normal_distribution<double> noise(0.0, opts.noise_stddev_luma);
    for (double& px : img) {
      px += noise(rng);
    }
  }

  scene.gray.assign(
      static_cast<size_t>(scene.height_px) * scene.stride_bytes, 0xAA);
  for (uint32_t y = 0; y < scene.height_px; ++y) {
    for (uint32_t x = 0; x < scene.width_px; ++x) {
      const double v = std::clamp(
          img[static_cast<size_t>(y) * scene.width_px + x], 0.0, 255.0);
      scene.gray[static_cast<size_t>(y) * scene.stride_bytes + x] =
          static_cast<uint8_t>(std::lround(v));
    }
  }
  return scene;
}

struct AccuracyStats {
  double mean_err_px{0.0};
  double max_err_px{0.0};
};

AccuracyStats VerifyCanonicalMatch(const CirclesGridDetectionResult& res,
                                   const RenderedScene& scene, int cols,
                                   int rows, double spacing_m) {
  EXPECT_TRUE(res.found) << "Detection failed: " << res.reason;
  EXPECT_EQ(res.cols, cols);
  EXPECT_EQ(res.rows, rows);
  const size_t expected = static_cast<size_t>(cols * rows);
  EXPECT_EQ(res.points.size(), expected);
  if (!res.found || res.points.size() != expected) {
    return {1e9, 1e9};
  }

  double sum_err = 0.0;
  double max_err = 0.0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const size_t idx = static_cast<size_t>(r * cols + c);
      const CirclesGridPoint& det = res.points[idx];
      const CirclesGridPoint& gt = scene.gt_points[idx];
      const std::array<double, 2> expected_obj =
          AsymmetricCirclesGridObjectPointM(c, r, spacing_m);
      EXPECT_NEAR(det.obj_x_m, expected_obj[0], 1e-12);
      EXPECT_NEAR(det.obj_y_m, expected_obj[1], 1e-12);
      EXPECT_TRUE(std::isfinite(det.img_u_px));
      EXPECT_TRUE(std::isfinite(det.img_v_px));

      const double err =
          std::hypot(det.img_u_px - gt.img_u_px, det.img_v_px - gt.img_v_px);
      sum_err += err;
      max_err = std::max(max_err, err);
    }
  }
  return {sum_err / static_cast<double>(expected), max_err};
}

TEST(CirclesGridDetectorTest, ConfigValidationAndObjectGeometry) {
  std::string err;
  CirclesGridConfig cfg{};
  EXPECT_TRUE(IsValidCirclesGridConfig(cfg, &err));
  EXPECT_EQ(cfg.cols, 4);
  EXPECT_EQ(cfg.rows, 11);
  EXPECT_DOUBLE_EQ(cfg.spacing_m, 0.018);

  // Verify exact OpenCV CALIB_CB_ASYMMETRIC_GRID object coordinates.
  EXPECT_EQ((AsymmetricCirclesGridObjectPointM(0, 0, 0.018)),
            (std::array<double, 2>{0.0, 0.0}));
  EXPECT_EQ((AsymmetricCirclesGridObjectPointM(3, 0, 0.018)),
            (std::array<double, 2>{6.0 * 0.018, 0.0}));
  EXPECT_EQ((AsymmetricCirclesGridObjectPointM(0, 1, 0.018)),
            (std::array<double, 2>{0.018, 0.018}));
  EXPECT_EQ((AsymmetricCirclesGridObjectPointM(3, 1, 0.018)),
            (std::array<double, 2>{7.0 * 0.018, 0.018}));
  EXPECT_EQ((AsymmetricCirclesGridObjectPointM(2, 10, 0.018)),
            (std::array<double, 2>{4.0 * 0.018, 10.0 * 0.018}));

  // Out-of-bounds and non-finite configurations must fail closed.
  EXPECT_FALSE(IsValidCirclesGridConfig({2, 11, 0.018}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig({16, 11, 0.018}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig({4, 2, 0.018}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig({4, 21, 0.018}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig({4, 11, 0.0}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig({4, 11, -0.018}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig({4, 11, 2.0}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig(
      {4, 11, std::numeric_limits<double>::quiet_NaN()}, &err));
  EXPECT_FALSE(IsValidCirclesGridConfig(
      {4, 11, std::numeric_limits<double>::infinity()}, &err));
}

TEST(CirclesGridDetectorTest, CleanDefault4x11SubpixelAccuracy) {
  RenderOptions opts{};
  const RenderedScene scene = RenderAsymmetricCirclesScene(opts);

  const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
      scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
      opts.spacing_m, scene.stride_bytes);
  const AccuracyStats stats =
      VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
  EXPECT_LT(stats.mean_err_px, 0.05) << "max_err_px=" << stats.max_err_px;
  EXPECT_LT(stats.max_err_px, 0.10);
}

TEST(CirclesGridDetectorTest, RotatedOrientationsCanonicalOrder) {
  for (double angle_deg : {0.0, 90.0, 180.0, 270.0, 37.0}) {
    RenderOptions opts{};
    opts.roll_deg = angle_deg;
    opts.dist_z_m = 0.58;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);

    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m, scene.stride_bytes);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, 0.08)
        << "angle_deg=" << angle_deg << " max_err_px=" << stats.max_err_px;
  }
}

TEST(CirclesGridDetectorTest, PerspectiveTilt40And50Degrees) {
  // Combined 40 deg tilt (pitch + yaw).
  {
    RenderOptions opts{};
    opts.pitch_deg = 34.0;
    opts.yaw_deg = 22.0;
    opts.roll_deg = 12.0;
    opts.dist_z_m = 0.56;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }

  // Steep 50 deg pitch tilt where vertical 2*s step foreshortens near diagonal step.
  {
    RenderOptions opts{};
    opts.pitch_deg = 50.0;
    opts.dist_z_m = 0.54;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }
}

TEST(CirclesGridDetectorTest, GaussianDefocusAndUnevenLighting) {
  // Moderate Gaussian defocus.
  {
    RenderOptions opts{};
    opts.blur_sigma_px = 2.5;
    opts.pitch_deg = 15.0;
    opts.roll_deg = -10.0;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }

  // Strong 3:1 multiplicative lighting gradient + defocus + sensor noise.
  {
    RenderOptions opts{};
    opts.uneven_lighting = true;
    opts.blur_sigma_px = 1.4;
    opts.noise_stddev_luma = 3.0;
    opts.yaw_deg = -20.0;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }
}

TEST(CirclesGridDetectorTest, BrownConradyRadialDistortion) {
  RenderOptions opts{};
  opts.camera.model = SyntheticLensModel::kBrownConrady;
  opts.camera.fx_px = 760.0;
  opts.camera.fy_px = 760.0;
  opts.camera.k1 = -0.32;
  opts.camera.k2 = 0.11;
  opts.camera.p1 = 0.002;
  opts.camera.p2 = -0.002;
  opts.camera.k3 = -0.015;
  opts.dist_z_m = 0.40;
  opts.pitch_deg = 22.0;
  opts.yaw_deg = -18.0;
  opts.shift_x_m = 0.04;
  opts.uneven_lighting = true;
  const RenderedScene scene = RenderAsymmetricCirclesScene(opts);

  const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
      scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
      opts.spacing_m);
  const AccuracyStats stats =
      VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
  EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
      << "max_err_px=" << stats.max_err_px;
}

TEST(CirclesGridDetectorTest, KannalaBrandtFisheyeDistortion) {
  // Centered wide-angle Kannala-Brandt equidistant fisheye + blur + gradient.
  {
    RenderOptions opts{};
    opts.camera.model = SyntheticLensModel::kKannalaBrandt;
    opts.camera.fx_px = 460.0;
    opts.camera.fy_px = 460.0;
    opts.camera.fisheye_k = {-0.04, 0.015, -0.003, 0.0005};
    opts.dist_z_m = 0.25;
    opts.pitch_deg = 20.0;
    opts.yaw_deg = 16.0;
    opts.shift_x_m = -0.03;
    opts.shift_y_m = 0.02;
    opts.blur_sigma_px = 1.0;
    opts.uneven_lighting = true;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);

    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }

  // Off-center corner fisheye view (strong radial curvature & tangential elongation).
  {
    RenderOptions opts{};
    opts.camera.model = SyntheticLensModel::kKannalaBrandt;
    opts.camera.fx_px = 420.0;
    opts.camera.fy_px = 420.0;
    opts.camera.fisheye_k = {-0.05, 0.012, -0.002, 0.0004};
    opts.dist_z_m = 0.28;
    opts.pitch_deg = -18.0;
    opts.yaw_deg = -24.0;
    opts.roll_deg = 15.0;
    opts.shift_x_m = 0.14;
    opts.shift_y_m = -0.04;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);

    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }
}

TEST(CirclesGridDetectorTest, MultiScaleClutterAndPaddedStride) {
  // Distant small target + padded stride + clutter (scale bar + hollow ring).
  {
    RenderOptions opts{};
    opts.dist_z_m = 1.35;
    opts.stride_bytes = kTestWidthPx + 64;
    opts.add_clutter = true;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m, scene.stride_bytes);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx)
        << "max_err_px=" << stats.max_err_px;
  }

  // Alternate smaller dimensions (3x3 minimum and 5x7).
  for (const auto& [cols, rows] :
       std::array<std::pair<int, int>, 2>{{{3, 3}, {5, 7}}}) {
    RenderOptions opts{};
    opts.cols = cols;
    opts.rows = rows;
    opts.dist_z_m = 0.45;
    opts.roll_deg = 90.0;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, cols, rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, cols, rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx);
  }

  // Even-row grid (4x6): verify canonical top-to-bottom deterministic ordering.
  {
    RenderOptions opts{};
    opts.cols = 4;
    opts.rows = 6;
    opts.dist_z_m = 0.45;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    const AccuracyStats stats =
        VerifyCanonicalMatch(res, scene, opts.cols, opts.rows, opts.spacing_m);
    EXPECT_LT(stats.mean_err_px, kMaxAllowedMeanErrPx);
  }
}

TEST(CirclesGridDetectorTest, FailClosedOnNegativeAndInvalidInputs) {
  // 1) Blank frames (black, white, mid-gray).
  for (uint8_t fill : {uint8_t{0}, uint8_t{128}, uint8_t{255}}) {
    std::vector<uint8_t> blank(640 * 480, fill);
    const CirclesGridDetectionResult res =
        DetectAsymmetricCirclesGrid(blank, 640, 480);
    EXPECT_FALSE(res.found);
    EXPECT_TRUE(res.points.empty());
    EXPECT_FALSE(res.reason.empty());
  }

  // 2) Random white noise.
  {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<uint8_t> noise(640 * 480);
    for (uint8_t& px : noise) {
      px = static_cast<uint8_t>(dist(rng));
    }
    const CirclesGridDetectionResult res =
        DetectAsymmetricCirclesGrid(noise, 640, 480);
    EXPECT_FALSE(res.found);
    EXPECT_TRUE(res.points.empty());
  }

  // 3) Occluded / missing interior circle AND occluded corner circle.
  for (int missing_idx : {0, 21, 43}) {
    RenderOptions opts{};
    opts.occluded_point_index = missing_idx;
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
        scene.gray, scene.width_px, scene.height_px, opts.cols, opts.rows,
        opts.spacing_m);
    EXPECT_FALSE(res.found) << "Should fail closed when circle " << missing_idx
                            << " is occluded";
    EXPECT_TRUE(res.points.empty());
  }

  // 4) Wrong cols/rows dimensions on a valid 4x11 target (both smaller and larger).
  {
    RenderOptions opts{};
    const RenderedScene scene = RenderAsymmetricCirclesScene(opts);
    for (const auto& [wrong_c, wrong_r] : std::array<std::pair<int, int>, 6>{
             {{4, 9}, {4, 10}, {3, 11}, {4, 12}, {5, 11}, {11, 4}}}) {
      const CirclesGridDetectionResult res = DetectAsymmetricCirclesGrid(
          scene.gray, scene.width_px, scene.height_px, wrong_c, wrong_r,
          opts.spacing_m);
      EXPECT_FALSE(res.found) << "Should fail closed for wrong dims ("
                              << wrong_c << "x" << wrong_r << ")";
      EXPECT_TRUE(res.points.empty());
    }
  }

  // 5) Symmetric (non-staggered) 4x11 circles grid and 10x7 checkerboard must fail closed.
  {
    std::vector<uint8_t> sym(kTestWidthPx * kTestHeightPx, 235);
    for (int r = 0; r < 11; ++r) {
      for (int c = 0; c < 4; ++c) {
        const double cx = 360.0 + c * 60.0;
        const double cy = 80.0 + r * 55.0;
        for (int y = static_cast<int>(cy - 18); y <= static_cast<int>(cy + 18); ++y) {
          for (int x = static_cast<int>(cx - 18); x <= static_cast<int>(cx + 18); ++x) {
            if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= 15.0 * 15.0) {
              sym[static_cast<size_t>(y) * kTestWidthPx + static_cast<size_t>(x)] = 20;
            }
          }
        }
      }
    }
    const CirclesGridDetectionResult sym_res =
        DetectAsymmetricCirclesGrid(sym, kTestWidthPx, kTestHeightPx, 4, 11);
    EXPECT_FALSE(sym_res.found);
    EXPECT_TRUE(sym_res.points.empty());

    std::vector<uint8_t> cb(kTestWidthPx * kTestHeightPx, 235);
    for (int r = 0; r < 7; ++r) {
      for (int c = 0; c < 10; ++c) {
        if (((r + c) & 1) == 0) {
          for (int y = 80 + r * 80; y < 80 + (r + 1) * 80; ++y) {
            for (int x = 240 + c * 80; x < 240 + (c + 1) * 80; ++x) {
              cb[static_cast<size_t>(y) * kTestWidthPx + static_cast<size_t>(x)] = 20;
            }
          }
        }
      }
    }
    const CirclesGridDetectionResult cb_res =
        DetectAsymmetricCirclesGrid(cb, kTestWidthPx, kTestHeightPx, 4, 11);
    EXPECT_FALSE(cb_res.found);
    EXPECT_TRUE(cb_res.points.empty());
  }

  // 6) Invalid API parameters, bad stride, tiny image, truncated buffer.
  {
    std::vector<uint8_t> buf(640 * 480, 200);
    EXPECT_FALSE(DetectAsymmetricCirclesGrid(buf, 640, 480, 2, 11).found);
    EXPECT_FALSE(DetectAsymmetricCirclesGrid(buf, 640, 480, 4, 21).found);
    EXPECT_FALSE(
        DetectAsymmetricCirclesGrid(buf, 640, 480, 4, 11, -0.01).found);
    EXPECT_FALSE(
        DetectAsymmetricCirclesGrid(
            buf, 640, 480, 4, 11, std::numeric_limits<double>::quiet_NaN())
            .found);
    EXPECT_FALSE(DetectAsymmetricCirclesGrid(buf, 16, 16).found);
    EXPECT_FALSE(
        DetectAsymmetricCirclesGrid(buf, 640, 480, 4, 11, 0.018, 320).found);
    EXPECT_FALSE(
        DetectAsymmetricCirclesGrid(std::span<const uint8_t>(buf.data(), 100),
                                    640, 480)
            .found);
  }
}

}  // namespace
}  // namespace vision
