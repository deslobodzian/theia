#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "core/aruco_dict.hpp"
#include "core/calibration_session.hpp"
#include "core/charuco_detector.hpp"
#include "core/circles_grid_detector.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {
namespace {

constexpr double kDegToRad = std::numbers::pi / 180.0;
constexpr int kSuperSamples = 4;

// Builds a board-to-camera SE(3) pose pivoting around `(center_x_m, center_y_m)`.
gpu_apriltags::SE3 MakeCenteredBoardPose(double center_x_m, double center_y_m,
                                         double rx_deg, double ry_deg,
                                         double rz_deg, double tx_m,
                                         double ty_m, double tz_m) {
  const double rx = rx_deg * kDegToRad;
  const double ry = ry_deg * kDegToRad;
  const double rz = rz_deg * kDegToRad;
  const double cx = std::cos(rx), sx = std::sin(rx);
  const double cy = std::cos(ry), sy = std::sin(ry);
  const double cz = std::cos(rz), sz = std::sin(rz);
  const gpu_apriltags::Mat3 Rx = {1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx};
  const gpu_apriltags::Mat3 Ry = {cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy};
  const gpu_apriltags::Mat3 Rz = {cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0};
  const gpu_apriltags::Mat3 R =
      gpu_apriltags::mat3_mul(Rz, gpu_apriltags::mat3_mul(Ry, Rx));

  const gpu_apriltags::Vec3 center_rot =
      gpu_apriltags::mat3_vec(R, {center_x_m, center_y_m, 0.0});
  gpu_apriltags::SE3 T;
  T.R = R;
  T.t = {tx_m - center_rot[0], ty_m - center_rot[1], tz_m - center_rot[2]};
  return T;
}

struct SyntheticFrameOptions {
  double black_level{22.0};
  double white_level{236.0};
  double background_level{110.0};
  double illum_x0{1.0};
  double illum_x1{1.0};
  double blur_sigma_px{0.0};
  double noise_sigma{0.0};
  uint32_t noise_seed{42};
  bool occlude{false};
  std::array<double, 4> occlude_rect_px{0.0, 0.0, 0.0, 0.0};
  uint8_t occlude_gray{130};
};

// Generic anti-aliased ray-plane renderer supporting any CameraModel
// (Pinhole, Brown-Conrady, Kannala-Brandt), illumination gradients, optical
// defocus blur, pixel noise, and rectangular occlusion.
template <typename ReflectanceFn>
std::vector<uint8_t> RenderPlanarTarget(const gpu_apriltags::CameraModel& cam,
                                        const gpu_apriltags::SE3& T_cam_board,
                                        double paper_min_x, double paper_max_x,
                                        double paper_min_y, double paper_max_y,
                                        const SyntheticFrameOptions& opt,
                                        ReflectanceFn&& eval_reflectance) {
  std::vector<uint8_t> pixels(static_cast<size_t>(cam.width * cam.height),
                              static_cast<uint8_t>(opt.background_level));

  // Project dense perimeter + interior samples to compute tight pixel ROI.
  int u_lo = cam.width;
  int u_hi = -1;
  int v_lo = cam.height;
  int v_hi = -1;
  constexpr int kGridSamples = 16;
  for (int iy = 0; iy <= kGridSamples; ++iy) {
    const double ty = static_cast<double>(iy) / kGridSamples;
    const double by = paper_min_y + ty * (paper_max_y - paper_min_y);
    for (int ix = 0; ix <= kGridSamples; ++ix) {
      const double tx = static_cast<double>(ix) / kGridSamples;
      const double bx = paper_min_x + tx * (paper_max_x - paper_min_x);
      const auto pr = cam.project(T_cam_board.transform_point({bx, by, 0.0}));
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
      const size_t idx = static_cast<size_t>((v - v_lo) * roi_w + (u - u_lo));
      bx_grid[idx] = r1[0] * px + r1[1] * py + r1[2] * pz;
      by_grid[idx] = r2[0] * px + r2[1] * py + r2[2] * pz;
    }
  }

  std::mt19937 rng(opt.noise_seed);
  std::normal_distribution<double> noise_dist(
      0.0, opt.noise_sigma > 0.0 ? opt.noise_sigma : 1.0);

  for (int v = 0; v < cam.height; ++v) {
    uint8_t* row = pixels.data() + static_cast<size_t>(v * cam.width);
    for (int u = 0; u < cam.width; ++u) {
      double val = opt.background_level;
      if (u >= u_lo && u <= u_hi && v >= v_lo && v <= v_hi) {
        const int ru = u - u_lo;
        const int rv = v - v_lo;
        const size_t idx = static_cast<size_t>(rv * roi_w + ru);
        const double bx0 = bx_grid[idx];
        const double by0 = by_grid[idx];
        if (std::isfinite(bx0) && std::isfinite(by0)) {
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
      const double fx = opt.illum_x0 +
                        (opt.illum_x1 - opt.illum_x0) *
                            (static_cast<double>(u) / std::max(1, cam.width - 1));
      val *= fx;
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

  if (opt.blur_sigma_px > 0.1) {
    const int r =
        std::clamp(static_cast<int>(std::ceil(2.5 * opt.blur_sigma_px)), 1, 8);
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
      const uint8_t* srow = pixels.data() + static_cast<size_t>(v * cam.width);
      for (int u = 0; u < cam.width; ++u) {
        double acc = 0.0;
        for (int k = -r; k <= r; ++k) {
          acc += kern[static_cast<size_t>(k + r)] *
                 static_cast<double>(srow[std::clamp(u + k, 0, cam.width - 1)]);
        }
        tmp[static_cast<size_t>(v * cam.width + u)] = acc;
      }
    }
    for (int v = 0; v < cam.height; ++v) {
      uint8_t* drow = pixels.data() + static_cast<size_t>(v * cam.width);
      for (int u = 0; u < cam.width; ++u) {
        double acc = 0.0;
        for (int k = -r; k <= r; ++k) {
          acc += kern[static_cast<size_t>(k + r)] *
                 tmp[static_cast<size_t>(
                     std::clamp(v + k, 0, cam.height - 1) * cam.width + u)];
        }
        drow[u] = static_cast<uint8_t>(std::clamp(std::lround(acc), 0L, 255L));
      }
    }
  }
  return pixels;
}

std::vector<uint8_t> RenderCharucoFrame(const gpu_apriltags::CameraModel& cam,
                                        const gpu_apriltags::SE3& T_cam_board,
                                        const CharucoBoardConfig& cfg,
                                        const SyntheticFrameOptions& opt) {
  const double sq = cfg.square_size_m;
  const double board_w = static_cast<double>(cfg.squares_x) * sq;
  const double board_h = static_cast<double>(cfg.squares_y) * sq;
  const double margin = 0.75 * sq;

  const ArucoDictionarySpec dict_spec = GetArucoDictionarySpec(cfg.dictionary);
  const int n_bits = dict_spec.marker_bits;
  const int total_cells = dict_spec.total_cells;
  const double pad = 0.5 * (cfg.square_size_m - cfg.marker_size_m);

  // Map square (r * squares_x + c) -> marker_id (-1 for black square).
  std::vector<int32_t> sq_to_id(
      static_cast<size_t>(cfg.squares_x * cfg.squares_y), -1);
  std::vector<std::vector<uint8_t>> marker_bits;
  int32_t next_id = 0;
  for (int r = 0; r < cfg.squares_y; ++r) {
    for (int c = 0; c < cfg.squares_x; ++c) {
      if (IsCharucoMarkerSquare(c, r, cfg.squares_y, cfg.legacy_pattern)) {
        sq_to_id[static_cast<size_t>(r * cfg.squares_x + c)] = next_id;
        auto bits = GetArucoMarkerBits(cfg.dictionary, next_id);
        marker_bits.push_back(bits.value_or(std::vector<uint8_t>{}));
        ++next_id;
      }
    }
  }

  return RenderPlanarTarget(
      cam, T_cam_board, -margin, board_w + margin, -margin, board_h + margin,
      opt, [&](double bx, double by) -> double {
        if (bx < -margin || bx > board_w + margin || by < -margin ||
            by > board_h + margin) {
          return opt.background_level;
        }
        if (bx < 0.0 || bx >= board_w || by < 0.0 || by >= board_h) {
          return opt.white_level;
        }
        const int c = std::clamp(static_cast<int>(std::floor(bx / sq)), 0,
                                 cfg.squares_x - 1);
        const int r = std::clamp(static_cast<int>(std::floor(by / sq)), 0,
                                 cfg.squares_y - 1);
        const int32_t mid = sq_to_id[static_cast<size_t>(r * cfg.squares_x + c)];
        if (mid < 0) return opt.black_level;

        const double lx = bx - static_cast<double>(c) * sq - pad;
        const double ly = by - static_cast<double>(r) * sq - pad;
        if (lx < 0.0 || lx >= cfg.marker_size_m || ly < 0.0 ||
            ly >= cfg.marker_size_m) {
          return opt.white_level;
        }
        const int cell_x = std::clamp(
            static_cast<int>(std::floor(lx * total_cells / cfg.marker_size_m)),
            0, total_cells - 1);
        const int cell_y = std::clamp(
            static_cast<int>(std::floor(ly * total_cells / cfg.marker_size_m)),
            0, total_cells - 1);
        if (cell_x == 0 || cell_x == total_cells - 1 || cell_y == 0 ||
            cell_y == total_cells - 1) {
          return opt.black_level;
        }
        const auto& bits = marker_bits[static_cast<size_t>(mid)];
        const uint8_t bit =
            bits[static_cast<size_t>((cell_y - 1) * n_bits + (cell_x - 1))];
        return (bit != 0) ? opt.white_level : opt.black_level;
      });
}

std::vector<uint8_t> RenderAsymmetricCirclesFrame(
    const gpu_apriltags::CameraModel& cam, const gpu_apriltags::SE3& T_cam_board,
    int cols, int rows, double spacing_m, double circle_diameter_m,
    const SyntheticFrameOptions& opt) {
  const double max_x = static_cast<double>(2 * (cols - 1) + 1) * spacing_m;
  const double max_y = static_cast<double>(rows - 1) * spacing_m;
  const double radius_m = 0.5 * circle_diameter_m;
  const double radius_sq = radius_m * radius_m;
  const double margin = 1.4 * spacing_m;

  std::vector<std::array<double, 2>> centers;
  centers.reserve(static_cast<size_t>(cols * rows));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      centers.push_back(AsymmetricCirclesGridObjectPointM(c, r, spacing_m));
    }
  }

  return RenderPlanarTarget(
      cam, T_cam_board, -margin, max_x + margin, -margin, max_y + margin, opt,
      [&](double bx, double by) -> double {
        if (bx < -margin || bx > max_x + margin || by < -margin ||
            by > max_y + margin) {
          return opt.background_level;
        }
        for (const auto& ctr : centers) {
          const double dx = bx - ctr[0];
          const double dy = by - ctr[1];
          if (dx * dx + dy * dy <= radius_sq) {
            return opt.black_level;
          }
        }
        return opt.white_level;
      });
}

struct PoseSpec {
  double rx_deg;
  double ry_deg;
  double rz_deg;
  double tx_m;
  double ty_m;
  double tz_m;
};

TEST(MultiTargetCalibrationSessionTest,
     CharucoEndToEndBrownConradyPartialOcclusionAndDuplicateGating) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      640.0, 642.0, 396.0, 304.0, 800, 600, -0.24, 0.08, 0.0012, -0.001, -0.015);

  CharucoBoardConfig cfg;
  cfg.squares_x = kDefaultCharucoSquaresX;
  cfg.squares_y = kDefaultCharucoSquaresY;
  cfg.square_size_m = kDefaultCharucoSquareSizeM;
  cfg.marker_size_m = kDefaultCharucoMarkerSizeM;
  cfg.dictionary = ArucoDictionaryId::k5x5_100;
  cfg.legacy_pattern = false;

  CalibrationSessionOptions opts;
  opts.camera_key = "usb-cam-charuco";
  opts.width = 800;
  opts.height = 600;
  opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
  opts.board_type = "charuco";
  opts.cols = cfg.squares_x;
  opts.rows = cfg.squares_y;
  opts.square_size_m = cfg.square_size_m;
  opts.marker_size_m = cfg.marker_size_m;
  opts.aruco_dictionary = "5x5_100";
  opts.legacy_pattern = false;

  CalibrationSession sess;
  sess.Start(opts);
  EXPECT_TRUE(sess.IsActive());
  EXPECT_TRUE(sess.IsImageBasedBoard());

  const auto init_status = sess.StatusJson();
  EXPECT_EQ(init_status["board_spec"]["board_type"], "charuco");
  EXPECT_EQ(init_status["board_spec"]["name"], "charuco_9x6");
  EXPECT_EQ(init_status["board_spec"]["cols"], 9);
  EXPECT_EQ(init_status["board_spec"]["rows"], 6);
  EXPECT_DOUBLE_EQ(init_status["board_spec"]["square_size_m"], 0.025);
  EXPECT_DOUBLE_EQ(init_status["board_spec"]["marker_size_m"], 0.01875);
  EXPECT_EQ(init_status["board_spec"]["aruco_dictionary"], "5x5_100");
  EXPECT_EQ(init_status["board_spec"]["legacy_pattern"], false);
  EXPECT_TRUE(init_status["live_preview_corners"].empty());
  EXPECT_TRUE(init_status["live_preview_corner_ids"].empty());
  EXPECT_NE(sess.guidance().find("ChArUco"), std::string::npos);

  const double cx_board = 0.5 * static_cast<double>(cfg.squares_x) * cfg.square_size_m;
  const double cy_board = 0.5 * static_cast<double>(cfg.squares_y) * cfg.square_size_m;

  // Blank preview fails closed cleanly.
  std::vector<uint8_t> blank(800u * 600u, 110);
  sess.UpdateLiveImagePreview(blank, 800, 600);
  EXPECT_FALSE(sess.live_board_detected());
  EXPECT_EQ(sess.live_matched_tags(), 0u);
  EXPECT_TRUE(sess.live_preview_corners().empty());
  EXPECT_TRUE(sess.live_preview_corner_ids().empty());

  // 15 diverse poses including genuinely cropped edge-of-frame corner sweeps.
  const std::vector<PoseSpec> poses = {
      {0.0, 0.0, 0.0, 0.00, 0.00, 0.48},
      // Top-left & top-right pushed past frame corners (~30-40% cropped off!)
      {18.0, 22.0, 5.0, -0.29, -0.19, 0.45},
      {26.0, -6.0, -4.0, 0.00, -0.14, 0.50},
      {-18.0, -24.0, 7.0, 0.29, -0.19, 0.45},
      // Mid-left & mid-right strong skew
      {6.0, 32.0, -8.0, -0.19, 0.01, 0.48},
      {-8.0, -32.0, 10.0, 0.19, -0.01, 0.48},
      // Bottom-left, bottom-center, bottom-right (edge-cropped!)
      {-24.0, 18.0, -6.0, -0.29, 0.19, 0.45},
      {-30.0, 4.0, 4.0, 0.01, 0.14, 0.50},
      {22.0, -22.0, -10.0, 0.29, 0.19, 0.45},
      // Near views (large span, strong radial distortion)
      {20.0, -16.0, 4.0, -0.03, 0.02, 0.34},
      {-22.0, 16.0, -6.0, 0.03, -0.02, 0.35},
      {12.0, 26.0, 16.0, 0.00, 0.00, 0.36},
      // Far views (<22% span)
      {14.0, -14.0, -5.0, -0.14, -0.10, 0.85},
      {-16.0, 12.0, 8.0, 0.14, 0.10, 0.86},
      // Center rotated view
      {28.0, 20.0, 22.0, -0.02, 0.02, 0.44},
  };

  uint32_t accepted = 0;
  uint32_t partial_views_seen = 0;
  std::vector<uint8_t> first_frame;
  gpu_apriltags::SE3 first_pose{};

  for (size_t i = 0; i < poses.size(); ++i) {
    SyntheticFrameOptions ropt;
    ropt.illum_x0 = (i % 2 == 0) ? 0.78 : 1.04;
    ropt.illum_x1 = (i % 2 == 0) ? 1.04 : 0.78;
    ropt.noise_sigma = 1.5;
    ropt.noise_seed = static_cast<uint32_t>(3000 + i);
    const auto T = MakeCenteredBoardPose(
        cx_board, cy_board, poses[i].rx_deg, poses[i].ry_deg, poses[i].rz_deg,
        poses[i].tx_m, poses[i].ty_m, poses[i].tz_m);
    const auto frame = RenderCharucoFrame(true_cam, T, cfg, ropt);

    if (i == 0) {
      first_frame = frame;
      first_pose = T;
    }

    // Exercise live preview on an edge-of-frame partial-occlusion view (i == 1).
    if (i == 1) {
      sess.UpdateLiveImagePreview(frame, 800, 600);
      ASSERT_TRUE(sess.live_board_detected());
      EXPECT_GT(sess.live_matched_tags(), 0u);
      const auto corners = sess.live_preview_corners();
      const auto ids = sess.live_preview_corner_ids();
      EXPECT_EQ(corners.size(), ids.size());
      EXPECT_GE(corners.size(), kMinCharucoDetectedCorners);
      EXPECT_LT(corners.size(), 40u)
          << "edge-of-frame view should be partially occluded";
      const auto st = sess.StatusJson();
      EXPECT_EQ(st["live_preview_corners"].size(), corners.size());
      EXPECT_EQ(st["live_preview_corner_ids"].size(), ids.size());

      // AprilTag UpdateLivePreview must not clobber ChArUco preview.
      sess.UpdateLivePreview({});
      EXPECT_TRUE(sess.live_board_detected());
      EXPECT_EQ(sess.live_preview_corner_ids().size(), ids.size());
    }

    const auto res = sess.AddImageSample(
        frame, 800, 600, 0, static_cast<int64_t>(i + 1) * 100'000'000LL);
    EXPECT_TRUE(res.accepted) << "ChArUco pose " << i << ": " << res.reason;
    if (res.accepted) {
      ++accepted;
      if (sess.live_matched_corners() < 40u) {
        ++partial_views_seen;
      }
    }
  }
  ASSERT_GE(accepted, 12u);
  EXPECT_GE(partial_views_seen, 2u);
  EXPECT_TRUE(sess.ready_to_solve());

  // Duplicate-pose gating across partial views: re-render pose 0 with the right
  // third of the board occluded so fewer corners are detected at the exact same
  // 3D pose; IsDuplicatePoseLocked() must still reject it cleanly.
  {
    SyntheticFrameOptions occ_opt;
    occ_opt.occlude = true;
    occ_opt.occlude_rect_px = {460.0, 0.0, 800.0, 600.0};
    const auto occ_same_pose =
        RenderCharucoFrame(true_cam, first_pose, cfg, occ_opt);
    const auto dup_partial = sess.AddImageSample(occ_same_pose, 800, 600);
    EXPECT_FALSE(dup_partial.accepted);
    EXPECT_NE(dup_partial.reason.find("similar"), std::string::npos);
  }

  // Solve & verify persistence.
  CameraConfigEntry cam_cfg;
  cam_cfg.stable_key = "usb-cam-charuco";
  const auto solved = sess.Solve(&cam_cfg);
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_EQ(solved.record.quality_label, "Good")
      << "reproj=" << solved.record.reproj_error_px
      << " held_out=" << solved.record.held_out_reproj_error_px
      << " max_corner_unc=" << solved.record.max_corner_uncertainty_px;
  EXPECT_LT(solved.record.reproj_error_px, 0.25);
  EXPECT_LT(solved.record.held_out_reproj_error_px, 0.25);
  EXPECT_TRUE(solved.applied_to_config);
  EXPECT_TRUE(solved.apply_rejected_reason.empty());
  ASSERT_NE(cam_cfg.FindUsableCalibration(800, 600), nullptr);

  const auto& est = solved.record.camera_model;
  EXPECT_NEAR(est.fx, true_cam.fx, 4.0);
  EXPECT_NEAR(est.fy, true_cam.fy, 4.0);
  EXPECT_NEAR(est.cx, true_cam.cx, 3.0);
  EXPECT_NEAR(est.cy, true_cam.cy, 3.0);
  EXPECT_NEAR(est.k1, true_cam.k1, 0.03);
  EXPECT_NEAR(est.k2, true_cam.k2, 0.06);

  // Verify deferred TryApplySolveResult works for ChArUco.
  CalibrationSolveResult deferred = sess.Solve(nullptr);
  ASSERT_TRUE(deferred.success);
  CameraConfigEntry cam_cfg2;
  cam_cfg2.stable_key = "usb-cam-charuco";
  EXPECT_TRUE(sess.TryApplySolveResult(&deferred, &cam_cfg2));
  EXPECT_NE(cam_cfg2.FindUsableCalibration(800, 600), nullptr);

  // Cancel clears both preview corners and corner IDs.
  sess.Cancel();
  EXPECT_FALSE(sess.live_board_detected());
  EXPECT_TRUE(sess.live_preview_corners().empty());
  EXPECT_TRUE(sess.live_preview_corner_ids().empty());
  EXPECT_TRUE(sess.StatusJson()["live_preview_corner_ids"].empty());
}

TEST(MultiTargetCalibrationSessionTest,
     AsymmetricCirclesEndToEndWithDefocusSolveAndApply) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      620.0, 622.0, 396.0, 304.0, 800, 600, -0.22, 0.07, 0.001, -0.001, -0.01);

  CalibrationSessionOptions opts;
  opts.camera_key = "usb-cam-circles";
  opts.width = 800;
  opts.height = 600;
  opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
  opts.board_type = "asymmetric_circles";
  opts.cols = kDefaultCirclesGridCols;
  opts.rows = kDefaultCirclesGridRows;
  opts.spacing_m = kDefaultCirclesGridSpacingM;
  opts.circle_diameter_m = kDefaultCirclesGridDiameterM;

  CalibrationSession sess;
  sess.Start(opts);
  EXPECT_TRUE(sess.IsImageBasedBoard());

  const auto init_status = sess.StatusJson();
  EXPECT_EQ(init_status["board_spec"]["board_type"], "asymmetric_circles");
  EXPECT_EQ(init_status["board_spec"]["name"], "asymmetric_circles_4x11");
  EXPECT_EQ(init_status["board_spec"]["cols"], 4);
  EXPECT_EQ(init_status["board_spec"]["rows"], 11);
  EXPECT_DOUBLE_EQ(init_status["board_spec"]["spacing_m"], 0.018);
  EXPECT_DOUBLE_EQ(init_status["board_spec"]["circle_diameter_m"], 0.011);
  EXPECT_NE(sess.guidance().find("circles grid"), std::string::npos);

  const double cx_board =
      0.5 * static_cast<double>(2 * (opts.cols - 1) + 1) * opts.spacing_m;
  const double cy_board = 0.5 * static_cast<double>(opts.rows - 1) * opts.spacing_m;

  const std::vector<PoseSpec> poses = {
      {0.0, 0.0, 0.0, 0.00, 0.00, 0.44},
      {18.0, 20.0, 6.0, -0.17, -0.10, 0.50},
      {26.0, -6.0, -5.0, 0.00, -0.10, 0.48},
      {-18.0, -22.0, 8.0, 0.17, -0.10, 0.50},
      {6.0, 30.0, -8.0, -0.18, 0.01, 0.46},
      {-8.0, -30.0, 10.0, 0.18, -0.01, 0.46},
      {-22.0, 18.0, -7.0, -0.17, 0.10, 0.50},
      {-28.0, 5.0, 4.0, 0.01, 0.10, 0.48},
      {22.0, -20.0, -10.0, 0.17, 0.10, 0.50},
      // Near views with slight optical defocus blur (circles grids excel here!)
      {16.0, -14.0, 5.0, -0.03, 0.01, 0.34},
      {-18.0, 16.0, -6.0, 0.03, -0.01, 0.35},
      {10.0, 24.0, 14.0, 0.00, 0.00, 0.36},
      // Far views
      {12.0, -12.0, -4.0, -0.12, -0.08, 0.90},
      {-14.0, 12.0, 6.0, 0.12, 0.08, 0.92},
      // Tilted rotated view
      {26.0, 18.0, 90.0, 0.00, 0.00, 0.42},
  };

  uint32_t accepted = 0;
  std::vector<uint8_t> first_frame;
  for (size_t i = 0; i < poses.size(); ++i) {
    SyntheticFrameOptions ropt;
    ropt.illum_x0 = (i % 2 == 0) ? 0.75 : 1.05;
    ropt.illum_x1 = (i % 2 == 0) ? 1.05 : 0.75;
    // Apply optical defocus blur on 5 of the views.
    ropt.blur_sigma_px = (i % 3 == 0) ? 1.5 : 0.0;
    ropt.noise_sigma = 1.5;
    ropt.noise_seed = static_cast<uint32_t>(4000 + i);
    const auto T = MakeCenteredBoardPose(
        cx_board, cy_board, poses[i].rx_deg, poses[i].ry_deg, poses[i].rz_deg,
        poses[i].tx_m, poses[i].ty_m, poses[i].tz_m);
    const auto frame = RenderAsymmetricCirclesFrame(
        true_cam, T, opts.cols, opts.rows, opts.spacing_m,
        opts.circle_diameter_m, ropt);

    if (i == 0) {
      first_frame = frame;
      sess.UpdateLiveImagePreview(frame, 800, 600);
      ASSERT_TRUE(sess.live_board_detected());
      EXPECT_EQ(sess.live_matched_tags(), 0u);
      EXPECT_EQ(sess.live_matched_corners(), 44u);
      EXPECT_EQ(sess.live_preview_corners().size(), 44u);
      EXPECT_TRUE(sess.live_preview_corner_ids().empty());
      const auto st = sess.StatusJson();
      EXPECT_EQ(st["live_preview_corners"].size(), 44u);
      EXPECT_TRUE(st["live_preview_corner_ids"].empty());

      // AprilTag UpdateLivePreview must not clobber circles preview.
      sess.UpdateLivePreview({});
      EXPECT_TRUE(sess.live_board_detected());
      EXPECT_EQ(sess.live_preview_corners().size(), 44u);
    }

    const auto res = sess.AddImageSample(
        frame, 800, 600, 0, static_cast<int64_t>(i + 1) * 100'000'000LL);
    EXPECT_TRUE(res.accepted) << "Circles pose " << i << ": " << res.reason;
    if (res.accepted) ++accepted;
  }
  ASSERT_GE(accepted, 12u);
  EXPECT_TRUE(sess.ready_to_solve());

  // Duplicate-pose rejection.
  const auto dup = sess.AddImageSample(first_frame, 800, 600);
  EXPECT_FALSE(dup.accepted);
  EXPECT_NE(dup.reason.find("similar"), std::string::npos);

  CameraConfigEntry cam_cfg;
  cam_cfg.stable_key = "usb-cam-circles";
  const auto solved = sess.Solve(&cam_cfg);
  ASSERT_TRUE(solved.success) << solved.error;
  std::string pv;
  for (size_t k = 0; k < solved.per_view_reproj_error_px.size(); ++k) {
    pv += " [" + std::to_string(k) + "]=" +
          std::to_string(solved.per_view_reproj_error_px[k]);
  }
  EXPECT_EQ(solved.record.quality_label, "Good")
      << "reproj=" << solved.record.reproj_error_px
      << " held_out=" << solved.record.held_out_reproj_error_px
      << " max_corner_unc=" << solved.record.max_corner_uncertainty_px
      << " fx_unc=" << solved.record.fx_uncertainty_px
      << " fy_unc=" << solved.record.fy_uncertainty_px << " views:" << pv;
  EXPECT_LT(solved.record.reproj_error_px, 0.25);
  EXPECT_LT(solved.record.held_out_reproj_error_px, 0.25);
  EXPECT_TRUE(solved.applied_to_config);
  EXPECT_TRUE(solved.apply_rejected_reason.empty());
  ASSERT_NE(cam_cfg.FindUsableCalibration(800, 600), nullptr);

  const auto& est = solved.record.camera_model;
  EXPECT_NEAR(est.fx, true_cam.fx, 4.0);
  EXPECT_NEAR(est.fy, true_cam.fy, 4.0);
  EXPECT_NEAR(est.cx, true_cam.cx, 3.0);
  EXPECT_NEAR(est.cy, true_cam.cy, 3.0);
  EXPECT_NEAR(est.k1, true_cam.k1, 0.03);

  // Verify deferred TryApplySolveResult works for asymmetric_circles.
  CalibrationSolveResult deferred = sess.Solve(nullptr);
  ASSERT_TRUE(deferred.success);
  CameraConfigEntry cam_cfg2;
  cam_cfg2.stable_key = "usb-cam-circles";
  EXPECT_TRUE(sess.TryApplySolveResult(&deferred, &cam_cfg2));
  EXPECT_NE(cam_cfg2.FindUsableCalibration(800, 600), nullptr);
}

TEST(MultiTargetCalibrationSessionTest,
     CharucoLegacyPatternAndConcurrentPreviewNoRace) {
  const auto cam =
      gpu_apriltags::CameraModel::make_pinhole(520.0, 520.0, 320.0, 240.0, 640, 480);
  CharucoBoardConfig cfg;
  cfg.squares_x = 7;
  cfg.squares_y = 5;
  cfg.square_size_m = 0.030;
  cfg.marker_size_m = 0.0225;
  cfg.dictionary = ArucoDictionaryId::k4x4_50;
  cfg.legacy_pattern = true;

  const auto T = MakeCenteredBoardPose(
      0.5 * 7 * cfg.square_size_m, 0.5 * 5 * cfg.square_size_m, 14.0, -12.0,
      5.0, 0.0, 0.0, 0.45);
  const auto frame = RenderCharucoFrame(cam, T, cfg, SyntheticFrameOptions{});
  const std::vector<uint8_t> blank(640u * 480u, 90);

  CalibrationSessionOptions opts;
  opts.camera_key = "tsan-charuco";
  opts.width = 640;
  opts.height = 480;
  opts.board_type = "charuco";
  opts.cols = cfg.squares_x;
  opts.rows = cfg.squares_y;
  opts.square_size_m = cfg.square_size_m;
  opts.marker_size_m = cfg.marker_size_m;
  opts.aruco_dictionary = "4x4_50";
  opts.legacy_pattern = true;

  CalibrationSession sess;
  sess.Start(opts);

  // Verify single-threaded detection works first.
  sess.UpdateLiveImagePreview(frame, 640, 480);
  ASSERT_TRUE(sess.live_board_detected());
  EXPECT_EQ(sess.live_preview_corners().size(), 24u);
  EXPECT_EQ(sess.live_preview_corner_ids().size(), 24u);

  std::atomic<bool> stop{false};
  std::thread preview_thread([&]() {
    int iter = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      if ((iter++ & 1) == 0) {
        sess.UpdateLiveImagePreview(frame, 640, 480);
      } else {
        sess.UpdateLiveImagePreview(blank, 640, 480);
      }
    }
  });

  std::thread status_thread([&]() {
    for (int i = 0; i < 60; ++i) {
      const auto j = sess.StatusJson();
      EXPECT_TRUE(j.contains("live_preview_corner_ids"));
      const auto pts = sess.live_preview_corners();
      const auto ids = sess.live_preview_corner_ids();
      EXPECT_TRUE(pts.empty() || pts.size() == 24u);
      EXPECT_TRUE(ids.empty() || ids.size() == 24u);
      sess.UpdateLivePreview({});
    }
  });

  std::thread lifecycle_thread([&]() {
    for (int i = 0; i < 4; ++i) {
      (void)sess.AddImageSample(frame, 640, 480);
      sess.Cancel();
      sess.Start(opts);
    }
  });

  status_thread.join();
  lifecycle_thread.join();
  stop.store(true, std::memory_order_relaxed);
  preview_thread.join();
}

TEST(MultiTargetCalibrationSessionTest,
     BoardSpecValidationAndFailClosedImageGuards) {
  // Invalid/NaN inputs clamp or fall back safely in builders & Start().
  const auto ch_bad = CalibrationBoardSpec::MakeCharuco(
      1, 99, std::numeric_limits<double>::quiet_NaN(), 99.0, "unknown_dict",
      true);
  EXPECT_EQ(ch_bad.board_type, "charuco");
  EXPECT_EQ(ch_bad.cols, kMinCharucoSquares);
  EXPECT_EQ(ch_bad.rows, kMaxCharucoSquares);
  EXPECT_DOUBLE_EQ(ch_bad.square_size_m, kDefaultCharucoSquareSizeM);
  EXPECT_DOUBLE_EQ(
      ch_bad.marker_size_m,
      kDefaultCharucoSquareSizeM * kMaxCharucoMarkerToSquareRatio);
  EXPECT_EQ(ch_bad.aruco_dictionary, std::string(kDefaultCharucoDictionary));
  EXPECT_TRUE(ch_bad.legacy_pattern);

  const auto ci_bad = CalibrationBoardSpec::MakeAsymmetricCircles(
      1, 99, -0.5, std::numeric_limits<double>::infinity());
  EXPECT_EQ(ci_bad.board_type, "asymmetric_circles");
  EXPECT_EQ(ci_bad.cols, kMinCirclesGridCols);
  EXPECT_EQ(ci_bad.rows, kMaxCirclesGridRows);
  EXPECT_DOUBLE_EQ(ci_bad.spacing_m, kDefaultCirclesGridSpacingM);
  EXPECT_GE(ci_bad.circle_diameter_m,
            ci_bad.spacing_m * kMinCirclesGridDiameterRatio);
  EXPECT_LE(ci_bad.circle_diameter_m,
            ci_bad.spacing_m * kMaxCirclesGridDiameterRatio);

  // AddImageSample fails closed on inactive or non-image-based sessions.
  CalibrationSession sess;
  std::vector<uint8_t> buf(640u * 480u, 100);
  EXPECT_FALSE(sess.AddImageSample(buf, 640, 480).accepted);

  CalibrationSessionOptions ag_opts;
  ag_opts.camera_key = "ag-cam";
  ag_opts.width = 640;
  ag_opts.height = 480;
  ag_opts.board_type = "aprilgrid";
  sess.Start(ag_opts);
  EXPECT_FALSE(sess.IsImageBasedBoard());
  const auto ag_res = sess.AddImageSample(buf, 640, 480);
  EXPECT_FALSE(ag_res.accepted);
  EXPECT_NE(ag_res.reason.find("image-based"), std::string::npos);

  // AddImageSample fails closed on resolution mismatch and dictionary overflow.
  CalibrationSessionOptions ch_opts;
  ch_opts.camera_key = "ch-cam";
  ch_opts.width = 640;
  ch_opts.height = 480;
  ch_opts.board_type = "charuco";
  ch_opts.cols = 20;
  ch_opts.rows = 20;
  ch_opts.aruco_dictionary = "4x4_50";  // needs 200 markers > 50 capacity
  sess.Start(ch_opts);
  EXPECT_TRUE(sess.IsImageBasedBoard());
  const auto dim_mismatch = sess.AddImageSample(buf, 320, 240);
  EXPECT_FALSE(dim_mismatch.accepted);
  EXPECT_NE(dim_mismatch.reason.find("do not match"), std::string::npos);
  const auto cap_overflow = sess.AddImageSample(buf, 640, 480);
  EXPECT_FALSE(cap_overflow.accepted);
  EXPECT_NE(cap_overflow.reason.find("capacity"), std::string::npos);
}

}  // namespace
}  // namespace vision
