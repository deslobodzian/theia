#include "core/charuco_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace vision {
namespace {

// Image dimension bounds and adaptive thresholding constants.
constexpr int kMinImageDimPx = 32;
constexpr int kMaxImageDimPx = 16384;
constexpr int kAdaptiveWindowSmallDivisor = 64;
constexpr int kAdaptiveWindowSmallMinRadiusPx = 5;
constexpr int kAdaptiveWindowSmallMaxRadiusPx = 11;
constexpr int kAdaptiveWindowMidDivisor = 24;
constexpr int kAdaptiveWindowMidMinRadiusPx = 13;
constexpr int kAdaptiveWindowMidMaxRadiusPx = 27;
constexpr int kAdaptiveWindowLargeDivisor = 10;
constexpr int kAdaptiveWindowLargeMinRadiusPx = 31;
constexpr int kAdaptiveWindowLargeMaxRadiusPx = 63;
// Local mean subtraction offset (gray levels) matching OpenCV ArUco default.
constexpr int kAdaptiveThresholdOffsetGray = 7;

// Contour and quadrilateral geometry filtering thresholds.
constexpr int kMinMarkerPerimeterSteps = 40;
constexpr int64_t kMaxCrackEdgesPerPixel = 4LL;
constexpr int64_t kCrackCycleGuardExtraSteps = 16LL;
constexpr double kInvQuadVertexCount = 0.25;
constexpr double kMinMarkerAreaPx2 = 100.0;
constexpr double kMaxMarkerAreaFrameFrac = 0.50;
constexpr double kMinQuadSidePx = 8.0;
constexpr double kMinQuadAreaRatio = 0.72;
constexpr double kMaxQuadAreaRatio = 1.32;
constexpr double kMaxQuadCornerAbsCosAngle = 0.95;
constexpr double kMaxQuadContourResidualFrac = 0.12;
constexpr std::array<double, 3> kDouglasPeuckerEpsFracs = {0.032, 0.050, 0.072};

// Subpixel marker edge-line fitting parameters.
constexpr double kEdgeLineTrimStartFrac = 0.18;
constexpr double kEdgeLineTrimEndFrac = 0.82;
constexpr int kEdgeLineMinSamples = 8;
constexpr int kEdgeLineMaxSamples = 28;
constexpr int kEdgeNormalSearchSmallRadiusPx = 2;
constexpr int kEdgeNormalSearchLargeRadiusPx = 3;
constexpr double kEdgeLargeLengthThresholdPx = 40.0;
constexpr double kMinEdgeGradientGray = 12.0;
constexpr int kMinEdgeLinePoints = 4;
constexpr double kEdgeLineInlierResidualPx = 1.5;
constexpr double kMaxEdgeCornerShiftFloorPx = 2.5;
constexpr double kMaxEdgeCornerShiftSideFrac = 0.12;
constexpr double kLineIntersectParallelEps = 1e-9;

// Marker bit sampling, Otsu thresholding, and border verification.
constexpr std::array<double, 3> kMarkerCellSampleOffsets = {0.30, 0.50, 0.70};
constexpr size_t kMarkerCellSampleCount =
    kMarkerCellSampleOffsets.size() * kMarkerCellSampleOffsets.size();
constexpr double kMinMarkerContrastGray = 20.0;
constexpr double kSingleBorderErrorMeanMarginFrac = 0.15;
constexpr double kMarkerClusterDistPerimFrac = 0.25;

// Planar homography & linear solver numerical tolerances.
constexpr double kLinearPivotEps = 1e-12;
constexpr double kHomographyMinScale = 1e-9;
constexpr double kHomographyMinW = 1e-9;
constexpr double kHomographyMinDet = 1e-12;
constexpr double kNormalEqRidgeEps = 1e-12;

// Inter-marker board consistency thresholds (tolerant of strong fisheye).
constexpr double kMarkerConsistencyBaseFrac = 0.45;
constexpr double kMarkerConsistencyPerSquareFrac = 0.18;
constexpr int kMarkerConsistencyLocalDistSquares = 3;
constexpr double kMarkerConsistencyMinAxisDot = 0.25;
constexpr double kMarkerConsistencyMinScaleRatio = 0.35;
constexpr double kMarkerConsistencyMaxScaleRatio = 2.80;
// Pristine adjacent-marker contradiction thresholds (catches wrong squares_x or
// wrong legacy_pattern even when most markers align under a 1-square shift).
constexpr double kContradictionMinContrastGray = 35.0;
constexpr double kContradictionMaxImgDistSquares = 2.5;
constexpr double kContradictionMinAxisDot = 0.70;
constexpr double kContradictionMinScaleRatio = 0.55;
constexpr double kContradictionMaxScaleRatio = 1.85;

// Chessboard corner prediction, 1-hop extrapolation, and refinement limits.
constexpr double kMaxAdjacentMarkerDisagreementFrac = 0.22;
constexpr int kExtrapolationMaxChebyshevSquares = 2;
constexpr size_t kExtrapolationMinNearbyMarkers = 2;
constexpr double kExtrapolationMaxAgreementFrac = 0.16;
constexpr double kExtrapolationLocalHomographyAgreeFrac = 0.15;
constexpr double kMinPredictedCornerBorderMarginPx = 3.0;
constexpr double kMinRefinedCornerBorderMarginPx = 2.0;
constexpr double kMinLocalSquareSizePx = 10.0;

// Two-stage marker-clear cornerSubPix parameters.
constexpr double kCoarseSubPixMinPadPx = 4.0;
constexpr double kCoarseSubPixWindowFrac = 0.14;
constexpr int kCoarseSubPixMinWindowRadiusPx = 3;
constexpr int kCoarseSubPixMaxWindowRadiusPx = 7;
constexpr int kCoarseSubPixMaxIters = 6;
constexpr double kFineSubPixPadScale = 0.90;
constexpr int kFineSubPixMinWindowRadiusPx = 2;
constexpr int kFineSubPixMaxWindowRadiusPx = 7;
constexpr int kFineSubPixMaxIters = 25;
constexpr double kSubPixSigmaRatio = 0.55;
constexpr double kSubPixMarkerClearanceScale = 0.80;
constexpr double kSubPixMinMaskClearanceFrac = 0.50;
constexpr double kSubPixMaskGuardPx = 0.75;
constexpr double kSubPixMaxStepPx = 1.5;
constexpr double kSubPixConvergenceEpsSqPx2 = 1e-8;
constexpr double kSubPixMaxDriftFloorPx = 3.5;
constexpr double kSubPixMaxDriftSquareFrac = 0.25;
constexpr double kSubPixMinEigenRatio = 0.08;
constexpr double kSubPixMinTensorEnergy = 80.0;

// Alternating-quadrant chessboard saddle polarity verification.
constexpr double kWhiteQuadrantInnerFrac = 0.50;
constexpr double kWhiteQuadrantOuterFrac = 0.70;
constexpr double kWhiteQuadrantMaxMarginFrac = 0.78;
constexpr double kWhiteQuadrantMinPixelOffsetPx = 1.2;
constexpr double kBlackQuadrantBaseFrac = 0.14;
constexpr double kBlackQuadrantExtraMarginFrac = 0.04;
constexpr double kBlackQuadrantSpreadFrac = 0.06;
constexpr double kBlackQuadrantMaxFrac = 0.24;
constexpr double kMinSaddleContrastGray = 15.0;

// Non-collinearity acceptance checks.
constexpr double kMinBoardCornerSpreadSquareFrac = 0.15;
constexpr double kMinImageCornerSpreadPx = 4.0;

struct Vec2 {
  double x{0.0};
  double y{0.0};
};

constexpr Vec2 operator+(Vec2 a, Vec2 b) noexcept {
  return {a.x + b.x, a.y + b.y};
}
constexpr Vec2 operator-(Vec2 a, Vec2 b) noexcept {
  return {a.x - b.x, a.y - b.y};
}
constexpr Vec2 operator*(Vec2 a, double s) noexcept {
  return {a.x * s, a.y * s};
}
constexpr double Dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
constexpr double Cross(Vec2 a, Vec2 b) noexcept {
  return a.x * b.y - a.y * b.x;
}
inline double NormSq(Vec2 a) noexcept { return Dot(a, a); }
inline double Norm(Vec2 a) noexcept { return std::sqrt(NormSq(a)); }
inline double Dist(Vec2 a, Vec2 b) noexcept { return Norm(a - b); }
inline bool IsFinite(Vec2 a) noexcept {
  return std::isfinite(a.x) && std::isfinite(a.y);
}

using Homography3x3 = std::array<double, 9>;

// Bilinear Gray8 lookup with strict bounds checking.
bool SampleGrayBilinear(std::span<const uint8_t> gray, int width, int height,
                        int stride, double u, double v,
                        double* out_val) noexcept {
  if (!std::isfinite(u) || !std::isfinite(v) || out_val == nullptr) {
    return false;
  }
  if (u < 0.0 || v < 0.0 || u > static_cast<double>(width - 1) ||
      v > static_cast<double>(height - 1)) {
    return false;
  }
  const int x0 = static_cast<int>(std::floor(u));
  const int y0 = static_cast<int>(std::floor(v));
  const int x1 = std::min(x0 + 1, width - 1);
  const int y1 = std::min(y0 + 1, height - 1);
  const double fx = u - static_cast<double>(x0);
  const double fy = v - static_cast<double>(y0);

  const double v00 = static_cast<double>(
      gray[static_cast<size_t>(y0) * static_cast<size_t>(stride) +
           static_cast<size_t>(x0)]);
  const double v10 = static_cast<double>(
      gray[static_cast<size_t>(y0) * static_cast<size_t>(stride) +
           static_cast<size_t>(x1)]);
  const double v01 = static_cast<double>(
      gray[static_cast<size_t>(y1) * static_cast<size_t>(stride) +
           static_cast<size_t>(x0)]);
  const double v11 = static_cast<double>(
      gray[static_cast<size_t>(y1) * static_cast<size_t>(stride) +
           static_cast<size_t>(x1)]);

  const double top = v00 + fx * (v10 - v00);
  const double bot = v01 + fx * (v11 - v01);
  *out_val = top + fy * (bot - top);
  return std::isfinite(*out_val);
}

// Solves an 8x8 linear system A * x = b via Gaussian elimination with partial
// pivoting.
bool SolveLinear8x8(std::array<std::array<double, 8>, 8> a,
                    std::array<double, 8> b,
                    std::array<double, 8>* out_x) noexcept {
  if (out_x == nullptr) return false;
  for (size_t col = 0; col < 8; ++col) {
    size_t pivot_row = col;
    double max_abs = std::abs(a[col][col]);
    for (size_t row = col + 1; row < 8; ++row) {
      const double v = std::abs(a[row][col]);
      if (v > max_abs) {
        max_abs = v;
        pivot_row = row;
      }
    }
    if (!std::isfinite(max_abs) || max_abs < kLinearPivotEps) return false;
    if (pivot_row != col) {
      std::swap(a[col], a[pivot_row]);
      std::swap(b[col], b[pivot_row]);
    }
    const double inv_pivot = 1.0 / a[col][col];
    for (size_t row = col + 1; row < 8; ++row) {
      const double factor = a[row][col] * inv_pivot;
      a[row][col] = 0.0;
      for (size_t k = col + 1; k < 8; ++k) {
        a[row][k] -= factor * a[col][k];
      }
      b[row] -= factor * b[col];
    }
  }
  for (int row = 7; row >= 0; --row) {
    const size_t r = static_cast<size_t>(row);
    double sum = b[r];
    for (size_t k = r + 1; k < 8; ++k) {
      sum -= a[r][k] * (*out_x)[k];
    }
    const double val = sum / a[r][r];
    if (!std::isfinite(val)) return false;
    (*out_x)[r] = val;
  }
  return true;
}

Homography3x3 Multiply3x3(const Homography3x3& a,
                          const Homography3x3& b) noexcept {
  Homography3x3 out{};
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 3; ++c) {
      out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                       a[r * 3 + 1] * b[1 * 3 + c] +
                       a[r * 3 + 2] * b[2 * 3 + c];
    }
  }
  return out;
}

double Determinant3x3(const Homography3x3& h) noexcept {
  return h[0] * (h[4] * h[8] - h[5] * h[7]) -
         h[1] * (h[3] * h[8] - h[5] * h[6]) +
         h[2] * (h[3] * h[7] - h[4] * h[6]);
}

// Hartley isotropic point normalization: translates centroid to origin and
// scales mean distance to sqrt(2).
bool ComputePointNormalization(std::span<const Vec2> pts, Vec2* out_mean,
                               double* out_scale) noexcept {
  if (pts.size() < 4 || out_mean == nullptr || out_scale == nullptr) {
    return false;
  }
  Vec2 mean{};
  for (const Vec2& p : pts) {
    if (!IsFinite(p)) return false;
    mean = mean + p;
  }
  const double inv_n = 1.0 / static_cast<double>(pts.size());
  mean = mean * inv_n;

  double mean_dist = 0.0;
  for (const Vec2& p : pts) {
    mean_dist += Dist(p, mean);
  }
  mean_dist *= inv_n;
  if (!std::isfinite(mean_dist) || mean_dist < kHomographyMinScale) {
    return false;
  }
  *out_mean = mean;
  *out_scale = std::sqrt(2.0) / mean_dist;
  return std::isfinite(*out_scale);
}

// Fits planar homography H mapping src[i] -> dst[i] using Hartley-normalized
// DLT (exact for 4 points, least-squares normal equations for > 4 points).
bool ComputeHomography(std::span<const Vec2> src, std::span<const Vec2> dst,
                       Homography3x3* out_h) noexcept {
  if (out_h == nullptr || src.size() != dst.size() || src.size() < 4) {
    return false;
  }
  Vec2 src_mean{};
  Vec2 dst_mean{};
  double src_scale = 0.0;
  double dst_scale = 0.0;
  if (!ComputePointNormalization(src, &src_mean, &src_scale) ||
      !ComputePointNormalization(dst, &dst_mean, &dst_scale)) {
    return false;
  }

  std::array<std::array<double, 8>, 8> ata{};
  std::array<double, 8> atb{};

  const auto accumulate_row = [&](const std::array<double, 8>& row,
                                  double rhs) {
    for (size_t r = 0; r < 8; ++r) {
      atb[r] += row[r] * rhs;
      for (size_t c = r; c < 8; ++c) {
        ata[r][c] += row[r] * row[c];
      }
    }
  };

  for (size_t i = 0; i < src.size(); ++i) {
    const double sx = (src[i].x - src_mean.x) * src_scale;
    const double sy = (src[i].y - src_mean.y) * src_scale;
    const double dx = (dst[i].x - dst_mean.x) * dst_scale;
    const double dy = (dst[i].y - dst_mean.y) * dst_scale;

    const std::array<double, 8> row_x = {sx, sy, 1.0, 0.0,     0.0,
                                         0.0, -dx * sx, -dx * sy};
    const std::array<double, 8> row_y = {0.0, 0.0, 0.0,      sx,
                                         sy,  1.0, -dy * sx, -dy * sy};
    accumulate_row(row_x, dx);
    accumulate_row(row_y, dy);
  }

  for (size_t r = 0; r < 8; ++r) {
    ata[r][r] += kNormalEqRidgeEps;
    for (size_t c = 0; c < r; ++c) {
      ata[r][c] = ata[c][r];
    }
  }

  std::array<double, 8> sol{};
  if (!SolveLinear8x8(ata, atb, &sol)) return false;

  const Homography3x3 h_norm = {sol[0], sol[1], sol[2], sol[3], sol[4],
                                sol[5], sol[6], sol[7], 1.0};
  const Homography3x3 t_src = {src_scale, 0.0, -src_scale * src_mean.x,
                               0.0,       src_scale, -src_scale * src_mean.y,
                               0.0,       0.0, 1.0};
  const double inv_dst = 1.0 / dst_scale;
  const Homography3x3 t_dst_inv = {inv_dst, 0.0, dst_mean.x,
                                   0.0,     inv_dst, dst_mean.y,
                                   0.0,     0.0, 1.0};

  Homography3x3 h = Multiply3x3(t_dst_inv, Multiply3x3(h_norm, t_src));
  if (std::abs(h[8]) > kHomographyMinW) {
    const double inv_h8 = 1.0 / h[8];
    for (double& v : h) v *= inv_h8;
  }
  for (const double v : h) {
    if (!std::isfinite(v)) return false;
  }
  if (std::abs(Determinant3x3(h)) < kHomographyMinDet) return false;

  // Verify all input points project on the same positive projective side.
  double first_w = 0.0;
  for (size_t i = 0; i < src.size(); ++i) {
    const double w = h[6] * src[i].x + h[7] * src[i].y + h[8];
    if (!std::isfinite(w) || std::abs(w) < kHomographyMinW) return false;
    if (i == 0) {
      first_w = w;
    } else if ((w > 0.0) != (first_w > 0.0)) {
      return false;
    }
  }
  if (first_w < 0.0) {
    for (double& v : h) v = -v;
  }

  *out_h = h;
  return true;
}

bool ApplyHomography(const Homography3x3& h, Vec2 pt, Vec2* out_pt) noexcept {
  if (out_pt == nullptr || !IsFinite(pt)) return false;
  const double w = h[6] * pt.x + h[7] * pt.y + h[8];
  if (!std::isfinite(w) || w <= kHomographyMinW) return false;
  const double inv_w = 1.0 / w;
  const double u = (h[0] * pt.x + h[1] * pt.y + h[2]) * inv_w;
  const double v = (h[3] * pt.x + h[4] * pt.y + h[5]) * inv_w;
  if (!std::isfinite(u) || !std::isfinite(v)) return false;
  *out_pt = {u, v};
  return true;
}

// Analytic Jacobian of H at `pt`, scaled by `step_m` so out_ex and out_ey are
// image pixel displacements corresponding to +1 board square along +X and +Y.
bool ComputeHomographySquareBasis(const Homography3x3& h, Vec2 pt,
                                  double step_m, Vec2* out_ex,
                                  Vec2* out_ey) noexcept {
  if (out_ex == nullptr || out_ey == nullptr || !IsFinite(pt) ||
      !std::isfinite(step_m) || step_m <= 0.0) {
    return false;
  }
  const double nx = h[0] * pt.x + h[1] * pt.y + h[2];
  const double ny = h[3] * pt.x + h[4] * pt.y + h[5];
  const double w = h[6] * pt.x + h[7] * pt.y + h[8];
  if (!std::isfinite(w) || w <= kHomographyMinW) return false;
  const double inv_w = 1.0 / w;
  const double inv_w2 = inv_w * inv_w;

  const Vec2 ex = {(h[0] * w - nx * h[6]) * inv_w2 * step_m,
                   (h[3] * w - ny * h[6]) * inv_w2 * step_m};
  const Vec2 ey = {(h[1] * w - nx * h[7]) * inv_w2 * step_m,
                   (h[4] * w - ny * h[7]) * inv_w2 * step_m};
  if (!IsFinite(ex) || !IsFinite(ey)) return false;
  *out_ex = ex;
  *out_ey = ey;
  return true;
}

// Builds a (width + 1) x (height + 1) 64-bit integral image for fast box means.
std::vector<uint64_t> BuildIntegralImage(std::span<const uint8_t> gray,
                                         int width, int height, int stride) {
  const size_t iw = static_cast<size_t>(width) + 1u;
  const size_t ih = static_cast<size_t>(height) + 1u;
  std::vector<uint64_t> integral(iw * ih, 0ULL);
  for (int y = 0; y < height; ++y) {
    uint64_t row_sum = 0ULL;
    const size_t src_row = static_cast<size_t>(y) * static_cast<size_t>(stride);
    const size_t prev_row = static_cast<size_t>(y) * iw;
    const size_t curr_row = static_cast<size_t>(y + 1) * iw;
    for (int x = 0; x < width; ++x) {
      row_sum += static_cast<uint64_t>(gray[src_row + static_cast<size_t>(x)]);
      integral[curr_row + static_cast<size_t>(x + 1)] =
          integral[prev_row + static_cast<size_t>(x + 1)] + row_sum;
    }
  }
  return integral;
}

void AdaptiveThresholdDark(const std::vector<uint64_t>& integral,
                           std::span<const uint8_t> gray, int width, int height,
                           int stride, int radius_px,
                           std::vector<uint8_t>* out_bin) {
  out_bin->assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0u);
  const size_t iw = static_cast<size_t>(width) + 1u;

  for (int y = 0; y < height; ++y) {
    const int y0 = std::max(0, y - radius_px);
    const int y1 = std::min(height, y + radius_px + 1);
    const uint64_t h_box = static_cast<uint64_t>(y1 - y0);
    const size_t row0 = static_cast<size_t>(y0) * iw;
    const size_t row1 = static_cast<size_t>(y1) * iw;
    const size_t src_row = static_cast<size_t>(y) * static_cast<size_t>(stride);
    const size_t dst_row = static_cast<size_t>(y) * static_cast<size_t>(width);

    for (int x = 0; x < width; ++x) {
      const int x0 = std::max(0, x - radius_px);
      const int x1 = std::min(width, x + radius_px + 1);
      const uint64_t area = h_box * static_cast<uint64_t>(x1 - x0);
      const uint64_t sum =
          integral[row1 + static_cast<size_t>(x1)] -
          integral[row0 + static_cast<size_t>(x1)] -
          integral[row1 + static_cast<size_t>(x0)] +
          integral[row0 + static_cast<size_t>(x0)];
      const uint64_t val =
          static_cast<uint64_t>(gray[src_row + static_cast<size_t>(x)]) +
          static_cast<uint64_t>(kAdaptiveThresholdOffsetGray);
      if (val * area < sum) {
        (*out_bin)[dst_row + static_cast<size_t>(x)] = 1u;
      }
    }
  }
}

struct OuterContour {
  std::vector<Vec2> points;
  double area_px2{0.0};
};

// Extracts all clockwise outer boundaries of 8-connected dark foreground
// components via crack-edge tracing. Each crack edge is visited at most once;
// holes have negative signed area and are discarded automatically.
std::vector<OuterContour> TraceOuterDarkContours(
    const std::vector<uint8_t>& bin, int width, int height) {
  const auto is_dark = [&](int x, int y) noexcept -> bool {
    if (x < 0 || x >= width || y < 0 || y >= height) return false;
    return bin[static_cast<size_t>(y) * static_cast<size_t>(width) +
               static_cast<size_t>(x)] != 0u;
  };

  std::vector<uint8_t> visited_top(
      static_cast<size_t>(width) * static_cast<size_t>(height), 0u);
  const int max_marker_perim = 2 * (width + height);
  const int64_t max_cycle_steps =
      kMaxCrackEdgesPerPixel * static_cast<int64_t>(width) *
          static_cast<int64_t>(height) +
      kCrackCycleGuardExtraSteps;
  const double max_marker_area =
      kMaxMarkerAreaFrameFrac * static_cast<double>(width) *
      static_cast<double>(height);

  // Direction table: 0=Right(+1,0), 1=Down(0,+1), 2=Left(-1,0), 3=Up(0,-1).
  constexpr std::array<int, 4> kDx = {1, 0, -1, 0};
  constexpr std::array<int, 4> kDy = {0, 1, 0, -1};
  // Ahead-left and ahead-right pixels relative to vertex (vx, vy) facing dir.
  constexpr std::array<int, 4> kLeftPxDx = {0, 0, -1, -1};
  constexpr std::array<int, 4> kLeftPxDy = {-1, 0, 0, -1};
  constexpr std::array<int, 4> kRightPxDx = {0, -1, -1, 0};
  constexpr std::array<int, 4> kRightPxDy = {0, 0, -1, -1};

  std::vector<OuterContour> contours;
  std::vector<Vec2> pts;

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (!is_dark(x, y) || is_dark(x, y - 1)) continue;
      const size_t start_idx =
          static_cast<size_t>(y) * static_cast<size_t>(width) +
          static_cast<size_t>(x);
      if (visited_top[start_idx] != 0u) continue;

      pts.clear();
      int vx = x;
      int vy = y;
      int dir = 0;
      int64_t steps = 0;
      bool keep_points = true;

      do {
        if (dir == 0 && vx >= 0 && vx < width && vy >= 0 && vy < height) {
          visited_top[static_cast<size_t>(vy) * static_cast<size_t>(width) +
                      static_cast<size_t>(vx)] = 1u;
        }
        vx += kDx[static_cast<size_t>(dir)];
        vy += kDy[static_cast<size_t>(dir)];
        ++steps;
        if (steps > max_marker_perim) {
          keep_points = false;
        }

        const bool left_dark =
            is_dark(vx + kLeftPxDx[static_cast<size_t>(dir)],
                    vy + kLeftPxDy[static_cast<size_t>(dir)]);
        const bool right_dark =
            is_dark(vx + kRightPxDx[static_cast<size_t>(dir)],
                    vy + kRightPxDy[static_cast<size_t>(dir)]);

        int next_dir = dir;
        if (left_dark) {
          next_dir = (dir + 3) & 3;
        } else if (right_dark) {
          next_dir = dir;
        } else {
          next_dir = (dir + 1) & 3;
        }

        if (next_dir != dir && keep_points) {
          pts.push_back(
              {static_cast<double>(vx) - 0.5, static_cast<double>(vy) - 0.5});
        }
        dir = next_dir;
      } while ((vx != x || vy != y || dir != 0) && steps < max_cycle_steps);

      if (!keep_points || steps < kMinMarkerPerimeterSteps || pts.size() < 4) {
        continue;
      }

      double area2 = 0.0;
      for (size_t i = 0; i < pts.size(); ++i) {
        const Vec2& p0 = pts[i];
        const Vec2& p1 = pts[(i + 1) % pts.size()];
        area2 += p0.x * p1.y - p1.x * p0.y;
      }
      const double area = 0.5 * area2;
      if (area < kMinMarkerAreaPx2 || area > max_marker_area) continue;

      contours.push_back(OuterContour{.points = pts, .area_px2 = area});
    }
  }

  return contours;
}

double PointToSegmentDistance(Vec2 p, Vec2 a, Vec2 b) noexcept {
  const Vec2 ab = b - a;
  const double len2 = NormSq(ab);
  if (len2 <= kLinearPivotEps) return Dist(p, a);
  const double t = std::clamp(Dot(p - a, ab) / len2, 0.0, 1.0);
  return Dist(p, a + ab * t);
}

// Iterative open-chain Douglas-Peucker simplification (includes endpoints).
void DouglasPeuckerOpen(const std::vector<Vec2>& chain, double eps_px,
                        std::vector<Vec2>* out_pts) {
  out_pts->clear();
  if (chain.size() < 2) return;

  std::vector<uint8_t> keep(chain.size(), 0u);
  keep.front() = 1u;
  keep.back() = 1u;

  std::vector<std::pair<size_t, size_t>> stack;
  stack.emplace_back(0, chain.size() - 1);

  while (!stack.empty()) {
    const auto [start, end] = stack.back();
    stack.pop_back();
    if (end <= start + 1) continue;

    double max_dist = -1.0;
    size_t max_idx = start;
    const Vec2 a = chain[start];
    const Vec2 b = chain[end];
    for (size_t i = start + 1; i < end; ++i) {
      const double d = PointToSegmentDistance(chain[i], a, b);
      if (d > max_dist) {
        max_dist = d;
        max_idx = i;
      }
    }
    if (max_dist > eps_px) {
      keep[max_idx] = 1u;
      stack.emplace_back(start, max_idx);
      stack.emplace_back(max_idx, end);
    }
  }

  for (size_t i = 0; i < chain.size(); ++i) {
    if (keep[i] != 0u) out_pts->push_back(chain[i]);
  }
}

bool ValidateConvexQuad(const std::array<Vec2, 4>& q,
                        const OuterContour& contour) noexcept {
  double area2 = 0.0;
  double min_side = std::numeric_limits<double>::max();
  for (size_t i = 0; i < 4; ++i) {
    if (!IsFinite(q[i])) return false;
    const Vec2& p0 = q[i];
    const Vec2& p1 = q[(i + 1) % 4];
    const Vec2& p2 = q[(i + 2) % 4];
    const Vec2 e0 = p1 - p0;
    const Vec2 e1 = p2 - p1;
    const double l0 = Norm(e0);
    const double l1 = Norm(e1);
    if (l0 < kMinQuadSidePx || l1 < kMinQuadSidePx) return false;
    min_side = std::min(min_side, l0);
    // Strict clockwise convexity in image coordinates (+x right, +y down).
    if (Cross(e0, e1) <= 0.0) return false;
    const double cos_ang = Dot(e0, e1) / (l0 * l1);
    if (std::abs(cos_ang) > kMaxQuadCornerAbsCosAngle) return false;
    area2 += p0.x * p1.y - p1.x * p0.y;
  }
  const double quad_area = 0.5 * area2;
  if (quad_area < kMinMarkerAreaPx2) return false;
  const double area_ratio = quad_area / contour.area_px2;
  if (area_ratio < kMinQuadAreaRatio || area_ratio > kMaxQuadAreaRatio) {
    return false;
  }

  // Verify all contour vertices stay reasonably close to the quad boundary
  // (tolerates moderate fisheye bowing while rejecting circles / L-shapes).
  const double max_allowed_res = kMaxQuadContourResidualFrac * min_side;
  for (const Vec2& p : contour.points) {
    double best_d = std::numeric_limits<double>::max();
    for (size_t e = 0; e < 4; ++e) {
      best_d =
          std::min(best_d, PointToSegmentDistance(p, q[e], q[(e + 1) % 4]));
    }
    if (best_d > max_allowed_res) return false;
  }
  return true;
}

bool FitConvexQuadToContour(const OuterContour& contour,
                            std::array<Vec2, 4>* out_quad) {
  if (out_quad == nullptr || contour.points.size() < 4) return false;
  const auto& pts = contour.points;
  const size_t n = pts.size();

  Vec2 centroid{};
  double perimeter = 0.0;
  for (size_t i = 0; i < n; ++i) {
    centroid = centroid + pts[i];
    perimeter += Dist(pts[i], pts[(i + 1) % n]);
  }
  centroid = centroid * (1.0 / static_cast<double>(n));
  if (!std::isfinite(perimeter) || perimeter < 4.0 * kMinQuadSidePx) {
    return false;
  }

  // Extremal opposite vertices split the closed loop cleanly at two corners.
  size_t i0 = 0;
  double best_d0 = -1.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = NormSq(pts[i] - centroid);
    if (d > best_d0) {
      best_d0 = d;
      i0 = i;
    }
  }
  size_t i1 = i0;
  double best_d1 = -1.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = NormSq(pts[i] - pts[i0]);
    if (d > best_d1) {
      best_d1 = d;
      i1 = i;
    }
  }
  if (i0 == i1) return false;

  std::vector<Vec2> chain_a;
  std::vector<Vec2> chain_b;
  chain_a.reserve(n);
  chain_b.reserve(n);
  for (size_t k = i0;; k = (k + 1) % n) {
    chain_a.push_back(pts[k]);
    if (k == i1) break;
  }
  for (size_t k = i1;; k = (k + 1) % n) {
    chain_b.push_back(pts[k]);
    if (k == i0) break;
  }

  std::vector<Vec2> poly_a;
  std::vector<Vec2> poly_b;
  std::vector<Vec2> poly;

  for (const double eps_frac : kDouglasPeuckerEpsFracs) {
    const double eps = eps_frac * perimeter;
    DouglasPeuckerOpen(chain_a, eps, &poly_a);
    DouglasPeuckerOpen(chain_b, eps, &poly_b);
    poly.clear();
    for (size_t i = 0; i + 1 < poly_a.size(); ++i) poly.push_back(poly_a[i]);
    for (size_t i = 0; i + 1 < poly_b.size(); ++i) poly.push_back(poly_b[i]);
    if (poly.size() != 4) continue;

    std::array<Vec2, 4> cand = {poly[0], poly[1], poly[2], poly[3]};
    if (ValidateConvexQuad(cand, contour)) {
      *out_quad = cand;
      return true;
    }
  }

  return false;
}

struct Line2D {
  // Unit normal (nx, ny) and offset c such that nx * x + ny * y + c = 0.
  double nx{0.0};
  double ny{0.0};
  double c{0.0};
};

struct WeightedPoint {
  Vec2 pt{};
  double weight{1.0};
};

// Weighted total least-squares line fit (smallest eigenvector of 2x2 cov).
bool FitWeightedLine(std::span<const WeightedPoint> pts,
                     Line2D* out_line) noexcept {
  if (out_line == nullptr || pts.size() < 2) return false;
  double sum_w = 0.0;
  Vec2 mean{};
  for (const auto& wp : pts) {
    if (!IsFinite(wp.pt) || !std::isfinite(wp.weight) || wp.weight <= 0.0) {
      continue;
    }
    sum_w += wp.weight;
    mean = mean + wp.pt * wp.weight;
  }
  if (sum_w <= kLinearPivotEps) return false;
  mean = mean * (1.0 / sum_w);

  double cxx = 0.0;
  double cxy = 0.0;
  double cyy = 0.0;
  for (const auto& wp : pts) {
    if (!IsFinite(wp.pt) || !std::isfinite(wp.weight) || wp.weight <= 0.0) {
      continue;
    }
    const double dx = wp.pt.x - mean.x;
    const double dy = wp.pt.y - mean.y;
    cxx += wp.weight * dx * dx;
    cxy += wp.weight * dx * dy;
    cyy += wp.weight * dy * dy;
  }

  // Tangent direction maximizes variance -> angle theta = 0.5 * atan2(2cxy, cxx-cyy).
  const double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
  const double tx = std::cos(theta);
  const double ty = std::sin(theta);
  // Unit normal perpendicular to tangent.
  const double nx = -ty;
  const double ny = tx;
  const double c = -(nx * mean.x + ny * mean.y);
  if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(c)) {
    return false;
  }
  *out_line = Line2D{.nx = nx, .ny = ny, .c = c};
  return true;
}

bool IntersectLines(const Line2D& l1, const Line2D& l2, Vec2* out_pt) noexcept {
  if (out_pt == nullptr) return false;
  const double det = l1.nx * l2.ny - l1.ny * l2.nx;
  if (!std::isfinite(det) || std::abs(det) < kLineIntersectParallelEps) {
    return false;
  }
  const double x = (l1.ny * l2.c - l2.ny * l1.c) / det;
  const double y = (l2.nx * l1.c - l1.nx * l2.c) / det;
  if (!std::isfinite(x) || !std::isfinite(y)) return false;
  *out_pt = {x, y};
  return true;
}

// Refines a clockwise candidate marker quad by locating subpixel gradient peaks
// along the middle section of all 4 edges and intersecting the 4 fitted lines.
// Falls back cleanly to the input coarse quad if any edge fit is degraded.
std::array<Vec2, 4> RefineQuadCornersSubpixel(
    std::span<const uint8_t> gray, int width, int height, int stride,
    const std::array<Vec2, 4>& coarse) {
  std::array<Line2D, 4> lines{};
  std::vector<WeightedPoint> edge_pts;
  std::vector<WeightedPoint> inliers;
  double min_side = std::numeric_limits<double>::max();

  for (size_t e = 0; e < 4; ++e) {
    const Vec2 a = coarse[e];
    const Vec2 b = coarse[(e + 1) % 4];
    const Vec2 ab = b - a;
    const double len = Norm(ab);
    if (len < kMinQuadSidePx) return coarse;
    min_side = std::min(min_side, len);

    const Vec2 tangent = ab * (1.0 / len);
    // Outward normal for clockwise winding in image coordinates (+x right, +y down).
    const Vec2 normal = {tangent.y, -tangent.x};

    const int num_samples = std::clamp(static_cast<int>(std::round(len * 0.5)),
                                       kEdgeLineMinSamples, kEdgeLineMaxSamples);
    const int search_r = (len >= kEdgeLargeLengthThresholdPx)
                             ? kEdgeNormalSearchLargeRadiusPx
                             : kEdgeNormalSearchSmallRadiusPx;
    const int profile_len = 2 * (search_r + 1) + 1;
    std::array<double, 2 * (kEdgeNormalSearchLargeRadiusPx + 1) + 1> profile{};

    edge_pts.clear();
    for (int s = 0; s < num_samples; ++s) {
      const double t =
          kEdgeLineTrimStartFrac +
          (kEdgeLineTrimEndFrac - kEdgeLineTrimStartFrac) *
              (static_cast<double>(s) / static_cast<double>(num_samples - 1));
      const Vec2 base = a + ab * t;

      bool all_ok = true;
      for (int idx = 0; idx < profile_len; ++idx) {
        const int off = idx - (search_r + 1);
        const Vec2 p = base + normal * static_cast<double>(off);
        if (!SampleGrayBilinear(gray, width, height, stride, p.x, p.y,
                                &profile[static_cast<size_t>(idx)])) {
          all_ok = false;
          break;
        }
      }
      if (!all_ok) continue;

      int best_idx = -1;
      double best_grad = kMinEdgeGradientGray;
      for (int idx = 1; idx < profile_len - 1; ++idx) {
        const double grad = 0.5 * (profile[static_cast<size_t>(idx + 1)] -
                                   profile[static_cast<size_t>(idx - 1)]);
        if (grad > best_grad) {
          best_grad = grad;
          best_idx = idx;
        }
      }
      if (best_idx < 0) continue;

      double sub_off = static_cast<double>(best_idx - (search_r + 1));
      if (best_idx >= 2 && best_idx <= profile_len - 3) {
        const double gm = 0.5 * (profile[static_cast<size_t>(best_idx)] -
                                 profile[static_cast<size_t>(best_idx - 2)]);
        const double g0 = best_grad;
        const double gp = 0.5 * (profile[static_cast<size_t>(best_idx + 2)] -
                                 profile[static_cast<size_t>(best_idx)]);
        const double denom = gm - 2.0 * g0 + gp;
        if (std::abs(denom) > kLinearPivotEps) {
          const double delta = std::clamp(0.5 * (gm - gp) / denom, -0.5, 0.5);
          sub_off += delta;
        }
      }
      edge_pts.push_back(WeightedPoint{.pt = base + normal * sub_off,
                                       .weight = best_grad});
    }

    if (static_cast<int>(edge_pts.size()) < kMinEdgeLinePoints) return coarse;
    Line2D initial_line{};
    if (!FitWeightedLine(edge_pts, &initial_line)) return coarse;

    inliers.clear();
    for (const auto& wp : edge_pts) {
      const double dist = std::abs(initial_line.nx * wp.pt.x +
                                   initial_line.ny * wp.pt.y + initial_line.c);
      if (dist <= kEdgeLineInlierResidualPx) {
        inliers.push_back(wp);
      }
    }
    if (static_cast<int>(inliers.size()) >= kMinEdgeLinePoints) {
      if (!FitWeightedLine(inliers, &lines[e])) lines[e] = initial_line;
    } else {
      lines[e] = initial_line;
    }
  }

  std::array<Vec2, 4> refined{};
  const double max_shift = std::max(kMaxEdgeCornerShiftFloorPx,
                                    kMaxEdgeCornerShiftSideFrac * min_side);
  for (size_t e = 0; e < 4; ++e) {
    Vec2 corner{};
    if (!IntersectLines(lines[e], lines[(e + 1) % 4], &corner)) return coarse;
    if (Dist(corner, coarse[(e + 1) % 4]) > max_shift) return coarse;
    refined[(e + 1) % 4] = corner;
  }

  // Ensure refined quad remains strictly convex clockwise.
  for (size_t i = 0; i < 4; ++i) {
    const Vec2 e0 = refined[(i + 1) % 4] - refined[i];
    const Vec2 e1 = refined[(i + 2) % 4] - refined[(i + 1) % 4];
    if (Norm(e0) < kMinQuadSidePx || Cross(e0, e1) <= 0.0) return coarse;
  }
  return refined;
}

// 1D Otsu threshold separating dark and bright marker cells.
bool ComputeOtsuThreshold(std::span<const double> values, double* out_thresh,
                          double* out_dark_mean,
                          double* out_light_mean) noexcept {
  if (values.size() < 4 || out_thresh == nullptr || out_dark_mean == nullptr ||
      out_light_mean == nullptr) {
    return false;
  }
  std::vector<double> sorted(values.begin(), values.end());
  std::sort(sorted.begin(), sorted.end());

  const double total_sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
  const size_t n = sorted.size();

  double best_var = -1.0;
  double best_t = 0.0;
  double best_m0 = 0.0;
  double best_m1 = 0.0;
  double prefix_sum = 0.0;

  for (size_t i = 0; i + 1 < n; ++i) {
    prefix_sum += sorted[i];
    if (sorted[i + 1] <= sorted[i] + kLinearPivotEps) continue;
    const double n0 = static_cast<double>(i + 1);
    const double n1 = static_cast<double>(n - i - 1);
    const double m0 = prefix_sum / n0;
    const double m1 = (total_sum - prefix_sum) / n1;
    const double diff = m1 - m0;
    const double between_var = n0 * n1 * diff * diff;
    if (between_var > best_var) {
      best_var = between_var;
      best_t = 0.5 * (sorted[i] + sorted[i + 1]);
      best_m0 = m0;
      best_m1 = m1;
    }
  }
  if (best_var <= 0.0 || !std::isfinite(best_t)) return false;
  *out_thresh = best_t;
  *out_dark_mean = best_m0;
  *out_light_mean = best_m1;
  return true;
}

struct DetectedMarker {
  int32_t marker_id{0};
  int square_col{0};
  int square_row{0};
  // Canonical marker corners (TL, TR, BR, BL) in image pixels.
  std::array<Vec2, 4> corners_px{};
  Vec2 center_px{};
  double perimeter_px{0.0};
  int hamming{0};
  int border_errors{0};
  double contrast_gray{0.0};
  // Homography mapping board meters (X, Y) -> image pixels (u, v).
  Homography3x3 h_board_to_img{};
  Vec2 local_ex_px{};
  Vec2 local_ey_px{};
  double local_square_px{0.0};
};

bool DecodeCandidateQuad(std::span<const uint8_t> gray, int width, int height,
                         int stride, const std::array<Vec2, 4>& quad_px,
                         const CharucoBoardConfig& config,
                         const ArucoDictionarySpec& dict_spec,
                         const std::vector<CharucoMarkerLayout>& board_markers,
                         DetectedMarker* out_marker) {
  if (out_marker == nullptr) return false;
  constexpr std::array<Vec2, 4> kUnitSquare = {
      Vec2{0.0, 0.0}, Vec2{1.0, 0.0}, Vec2{1.0, 1.0}, Vec2{0.0, 1.0}};

  Homography3x3 h_unit{};
  if (!ComputeHomography(kUnitSquare, quad_px, &h_unit)) return false;

  const int g = dict_spec.total_cells;
  const int n = dict_spec.marker_bits;
  const double inv_g = 1.0 / static_cast<double>(g);

  std::vector<double> cell_vals(static_cast<size_t>(g * g), 0.0);
  std::array<double, kMarkerCellSampleCount> samples{};

  for (int r = 0; r < g; ++r) {
    for (int c = 0; c < g; ++c) {
      size_t k = 0;
      for (const double off_r : kMarkerCellSampleOffsets) {
        for (const double off_c : kMarkerCellSampleOffsets) {
          Vec2 img_pt{};
          const Vec2 unit_pt = {(static_cast<double>(c) + off_c) * inv_g,
                                (static_cast<double>(r) + off_r) * inv_g};
          if (!ApplyHomography(h_unit, unit_pt, &img_pt)) return false;
          if (!SampleGrayBilinear(gray, width, height, stride, img_pt.x,
                                  img_pt.y, &samples[k])) {
            return false;
          }
          ++k;
        }
      }
      const size_t mid = samples.size() / 2;
      std::nth_element(samples.begin(), samples.begin() + mid, samples.end());
      cell_vals[static_cast<size_t>(r * g + c)] = samples[mid];
    }
  }

  double thresh = 0.0;
  double dark_mean = 0.0;
  double light_mean = 0.0;
  if (!ComputeOtsuThreshold(cell_vals, &thresh, &dark_mean, &light_mean)) {
    return false;
  }
  const double contrast = light_mean - dark_mean;
  if (contrast < kMinMarkerContrastGray) return false;

  // Verify black outer border.
  int border_errors = 0;
  double border_sum = 0.0;
  int border_count = 0;
  for (int r = 0; r < g; ++r) {
    for (int c = 0; c < g; ++c) {
      if (r == 0 || r == g - 1 || c == 0 || c == g - 1) {
        const double v = cell_vals[static_cast<size_t>(r * g + c)];
        border_sum += v;
        ++border_count;
        if (v >= thresh) ++border_errors;
      }
    }
  }
  if (border_errors > 1) return false;
  const double border_mean = border_sum / static_cast<double>(border_count);
  if (border_errors == 1 &&
      border_mean >= thresh - kSingleBorderErrorMeanMarginFrac * contrast) {
    return false;
  }

  // Extract N x N inner bit matrix.
  std::vector<uint8_t> bits(static_cast<size_t>(n * n), 0u);
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      const double v = cell_vals[static_cast<size_t>((r + 1) * g + (c + 1))];
      bits[static_cast<size_t>(r * n + c)] = (v >= thresh) ? 1u : 0u;
    }
  }

  int32_t marker_id = -1;
  int rotation = 0;
  int hamming = 0;
  if (!DecodeArucoBits(config.dictionary, bits, &marker_id, &rotation,
                       &hamming)) {
    return false;
  }
  // Fail closed on simultaneous border anomaly and data-bit error.
  if (border_errors > 0 && hamming > 0) return false;
  if (marker_id < 0 ||
      static_cast<size_t>(marker_id) >= board_markers.size()) {
    return false;
  }

  // Reorder corners to canonical (TL, TR, BR, BL).
  std::array<Vec2, 4> canonical{};
  for (size_t j = 0; j < 4; ++j) {
    canonical[j] = quad_px[(j + static_cast<size_t>(rotation)) % 4];
  }

  const CharucoMarkerLayout& layout =
      board_markers[static_cast<size_t>(marker_id)];
  std::array<Vec2, 4> board_corners{};
  Vec2 board_center{};
  for (size_t j = 0; j < 4; ++j) {
    board_corners[j] = {layout.corners_m[j][0], layout.corners_m[j][1]};
    board_center = board_center + board_corners[j];
  }
  board_center = board_center * kInvQuadVertexCount;

  Homography3x3 h_board{};
  if (!ComputeHomography(board_corners, canonical, &h_board)) return false;

  Vec2 ex{};
  Vec2 ey{};
  if (!ComputeHomographySquareBasis(h_board, board_center, config.square_size_m,
                                    &ex, &ey)) {
    return false;
  }
  // Board (+X right, +Y down) viewed from front must have positive Jacobian det.
  if (Cross(ex, ey) <= 0.0) return false;

  const double local_sq_px = 0.5 * (Norm(ex) + Norm(ey));
  if (!std::isfinite(local_sq_px) || local_sq_px < kMinLocalSquareSizePx) {
    return false;
  }

  Vec2 center_px{};
  double perim_px = 0.0;
  for (size_t j = 0; j < 4; ++j) {
    center_px = center_px + canonical[j];
    perim_px += Dist(canonical[j], canonical[(j + 1) % 4]);
  }
  center_px = center_px * kInvQuadVertexCount;

  *out_marker = DetectedMarker{
      .marker_id = marker_id,
      .square_col = layout.square_col,
      .square_row = layout.square_row,
      .corners_px = canonical,
      .center_px = center_px,
      .perimeter_px = perim_px,
      .hamming = hamming,
      .border_errors = border_errors,
      .contrast_gray = contrast,
      .h_board_to_img = h_board,
      .local_ex_px = ex,
      .local_ey_px = ey,
      .local_square_px = local_sq_px,
  };
  return true;
}

bool IsBetterMarkerDetection(const DetectedMarker& cand,
                             const DetectedMarker& cur) noexcept {
  if (cand.border_errors != cur.border_errors) {
    return cand.border_errors < cur.border_errors;
  }
  if (cand.hamming != cur.hamming) return cand.hamming < cur.hamming;
  return cand.contrast_gray > cur.contrast_gray;
}

// Filters detected markers by pairwise geometric board consistency and resolves
// duplicate marker IDs to the largest mutually consistent component.
// Sets *out_layout_contradiction = true and returns empty if a pristine
// same-board marker contradicts the configured layout (e.g. wrong squares_x or
// legacy_pattern).
std::vector<DetectedMarker> FilterConsistentMarkers(
    const std::vector<DetectedMarker>& raw, double square_size_m,
    bool* out_layout_contradiction) {
  if (out_layout_contradiction != nullptr) *out_layout_contradiction = false;
  if (raw.size() < 2) return {};

  const auto marker_board_center = [&](const DetectedMarker& m) -> Vec2 {
    return {(static_cast<double>(m.square_col) + 0.5) * square_size_m,
            (static_cast<double>(m.square_row) + 0.5) * square_size_m};
  };

  const size_t n = raw.size();
  std::vector<std::vector<size_t>> adj(n);

  for (size_t i = 0; i < n; ++i) {
    const Vec2 ci = marker_board_center(raw[i]);
    const Vec2 ex_i = raw[i].local_ex_px * (1.0 / Norm(raw[i].local_ex_px));
    const Vec2 ey_i = raw[i].local_ey_px * (1.0 / Norm(raw[i].local_ey_px));

    for (size_t j = i + 1; j < n; ++j) {
      if (raw[i].marker_id == raw[j].marker_id) continue;

      const int dist_sq = std::max(std::abs(raw[i].square_col - raw[j].square_col),
                                   std::abs(raw[i].square_row - raw[j].square_row));
      const Vec2 cj = marker_board_center(raw[j]);

      Vec2 pred_j{};
      Vec2 pred_i{};
      if (!ApplyHomography(raw[i].h_board_to_img, cj, &pred_j) ||
          !ApplyHomography(raw[j].h_board_to_img, ci, &pred_i)) {
        continue;
      }

      const double tol_frac =
          kMarkerConsistencyBaseFrac +
          kMarkerConsistencyPerSquareFrac * static_cast<double>(dist_sq);
      if (Dist(pred_j, raw[j].center_px) > tol_frac * raw[i].local_square_px ||
          Dist(pred_i, raw[i].center_px) > tol_frac * raw[j].local_square_px) {
        continue;
      }

      if (dist_sq <= kMarkerConsistencyLocalDistSquares) {
        const Vec2 ex_j = raw[j].local_ex_px * (1.0 / Norm(raw[j].local_ex_px));
        const Vec2 ey_j = raw[j].local_ey_px * (1.0 / Norm(raw[j].local_ey_px));
        if (Dot(ex_i, ex_j) < kMarkerConsistencyMinAxisDot ||
            Dot(ey_i, ey_j) < kMarkerConsistencyMinAxisDot) {
          continue;
        }
        const double scale_ratio =
            raw[i].local_square_px / raw[j].local_square_px;
        if (scale_ratio < kMarkerConsistencyMinScaleRatio ||
            scale_ratio > kMarkerConsistencyMaxScaleRatio) {
          continue;
        }
      }

      adj[i].push_back(j);
      adj[j].push_back(i);
    }
  }

  // Find the largest connected component of consistent markers (size >= 2).
  std::vector<uint8_t> visited(n, 0u);
  std::vector<size_t> best_comp;
  for (size_t i = 0; i < n; ++i) {
    if (visited[i] != 0u || adj[i].empty()) continue;
    std::vector<size_t> comp;
    std::queue<size_t> q;
    visited[i] = 1u;
    q.push(i);
    while (!q.empty()) {
      const size_t u = q.front();
      q.pop();
      comp.push_back(u);
      for (const size_t v : adj[u]) {
        if (visited[v] == 0u) {
          visited[v] = 1u;
          q.push(v);
        }
      }
    }
    if (comp.size() > best_comp.size()) {
      best_comp = std::move(comp);
    }
  }

  if (best_comp.size() < 2) return {};

  // Check whether any pristine, orientation- and scale-aligned marker sitting
  // physically right on the same board contradicts the consistent component.
  // This catches misconfigured legacy_pattern or board dimensions fail-closed.
  std::vector<uint8_t> in_best(n, 0u);
  for (const size_t idx : best_comp) in_best[idx] = 1u;

  for (size_t i = 0; i < n; ++i) {
    if (in_best[i] != 0u) continue;
    const DetectedMarker& cand = raw[i];
    if (cand.hamming != 0 || cand.border_errors != 0 ||
        cand.contrast_gray < kContradictionMinContrastGray) {
      continue;
    }
    const Vec2 ex_c = cand.local_ex_px * (1.0 / Norm(cand.local_ex_px));
    const Vec2 ey_c = cand.local_ey_px * (1.0 / Norm(cand.local_ey_px));

    for (const size_t idx : best_comp) {
      const DetectedMarker& in = raw[idx];
      if (Dist(cand.center_px, in.center_px) >
          kContradictionMaxImgDistSquares * in.local_square_px) {
        continue;
      }
      const double scale_ratio = cand.local_square_px / in.local_square_px;
      if (scale_ratio < kContradictionMinScaleRatio ||
          scale_ratio > kContradictionMaxScaleRatio) {
        continue;
      }
      const Vec2 ex_in = in.local_ex_px * (1.0 / Norm(in.local_ex_px));
      const Vec2 ey_in = in.local_ey_px * (1.0 / Norm(in.local_ey_px));
      if (Dot(ex_c, ex_in) >= kContradictionMinAxisDot &&
          Dot(ey_c, ey_in) >= kContradictionMinAxisDot) {
        if (out_layout_contradiction != nullptr) {
          *out_layout_contradiction = true;
        }
        return {};
      }
    }
  }

  // Deduplicate any conflicting duplicate marker IDs within the component,
  // preferring higher consistency degree then detection quality.
  std::vector<DetectedMarker> result;
  std::vector<size_t> best_degree;
  for (const size_t idx : best_comp) {
    const DetectedMarker& cand = raw[idx];
    const size_t deg = adj[idx].size();
    bool replaced = false;
    for (size_t k = 0; k < result.size(); ++k) {
      if (result[k].marker_id == cand.marker_id) {
        if (deg > best_degree[k] ||
            (deg == best_degree[k] && IsBetterMarkerDetection(cand, result[k]))) {
          result[k] = cand;
          best_degree[k] = deg;
        }
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      result.push_back(cand);
      best_degree.push_back(deg);
    }
  }
  return result;
}

// Runs one stage of iterative gradient-orthogonality cornerSubPix with optional
// 4-quadrant symmetric masking of the adjacent ArUco marker interior.
// Uses linear gradient-magnitude weighting w * ||g|| * (g_hat . (p - x))^2
// (equivalent to weighting g g^T by 1 / ||g||) so sharp Nyquist-sampled step
// edges converge to the exact first-moment edge centroid without blur leakage
// from nearby ArUco marker borders.
bool RunCornerSubPixStage(std::span<const uint8_t> gray, int width, int height,
                          int stride, int win_r, int max_iters,
                          bool apply_marker_mask, double jinv_00,
                          double jinv_01, double jinv_10, double jinv_11,
                          double marker_mask_thresh_sq, Vec2* io_pt,
                          double* out_lambda_min, double* out_lambda_max) {
  if (io_pt == nullptr || !IsFinite(*io_pt) || win_r < 2) return false;

  const int patch_rad = win_r + 1;
  const int patch_dim = 2 * patch_rad + 1;
  std::vector<double> patch(static_cast<size_t>(patch_dim * patch_dim), 0.0);

  const double sigma =
      std::max(1.0, kSubPixSigmaRatio * static_cast<double>(win_r));
  const double inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);

  Vec2 cur = *io_pt;
  double last_lmin = 0.0;
  double last_lmax = 0.0;

  for (int iter = 0; iter < max_iters; ++iter) {
    for (int dy = -patch_rad; dy <= patch_rad; ++dy) {
      for (int dx = -patch_rad; dx <= patch_rad; ++dx) {
        const size_t idx =
            static_cast<size_t>((dy + patch_rad) * patch_dim + (dx + patch_rad));
        if (!SampleGrayBilinear(gray, width, height, stride,
                                cur.x + static_cast<double>(dx),
                                cur.y + static_cast<double>(dy), &patch[idx])) {
          return false;
        }
      }
    }

    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double bb1 = 0.0;
    double bb2 = 0.0;
    double energy_a = 0.0;
    double energy_b = 0.0;
    double energy_c = 0.0;

    for (int dy = -win_r; dy <= win_r; ++dy) {
      for (int dx = -win_r; dx <= win_r; ++dx) {
        if (apply_marker_mask) {
          const double dxf = static_cast<double>(dx);
          const double dyf = static_cast<double>(dy);
          const double sq_x = std::abs(jinv_00 * dxf + jinv_01 * dyf);
          const double sq_y = std::abs(jinv_10 * dxf + jinv_11 * dyf);
          // Symmetric across all 4 quadrants: preserves the full chessboard
          // cross axes (sq_x ~ 0 or sq_y ~ 0) while excluding marker borders.
          if (sq_x >= marker_mask_thresh_sq && sq_y >= marker_mask_thresh_sq) {
            continue;
          }
        }

        const int py = dy + patch_rad;
        const int px = dx + patch_rad;
        const double gx =
            0.5 * (patch[static_cast<size_t>(py * patch_dim + px + 1)] -
                   patch[static_cast<size_t>(py * patch_dim + px - 1)]);
        const double gy =
            0.5 * (patch[static_cast<size_t>((py + 1) * patch_dim + px)] -
                   patch[static_cast<size_t>((py - 1) * patch_dim + px)]);
        const double gnorm = std::hypot(gx, gy);
        if (gnorm <= kLinearPivotEps) continue;

        const double r2 = static_cast<double>(dx * dx + dy * dy);
        const double w = std::exp(-r2 * inv_2sigma2);
        const double inv_gnorm = 1.0 / gnorm;

        const double w_lin = w * inv_gnorm;
        const double gxx = w_lin * gx * gx;
        const double gxy = w_lin * gx * gy;
        const double gyy = w_lin * gy * gy;

        a += gxx;
        b += gxy;
        c += gyy;
        bb1 += gxx * static_cast<double>(dx) + gxy * static_cast<double>(dy);
        bb2 += gxy * static_cast<double>(dx) + gyy * static_cast<double>(dy);

        energy_a += w * gx * gx;
        energy_b += w * gx * gy;
        energy_c += w * gy * gy;
      }
    }

    const double e_trace = energy_a + energy_c;
    const double det = a * c - b * b;
    if (!std::isfinite(e_trace) || !std::isfinite(det) ||
        e_trace <= kSubPixMinTensorEnergy || det <= kLinearPivotEps) {
      return false;
    }

    const double e_disc = std::sqrt(
        std::max(0.0, (energy_a - energy_c) * (energy_a - energy_c) +
                          4.0 * energy_b * energy_b));
    last_lmax = 0.5 * (e_trace + e_disc);
    last_lmin = 0.5 * (e_trace - e_disc);
    if (last_lmax <= kSubPixMinTensorEnergy ||
        last_lmin < kSubPixMinEigenRatio * last_lmax) {
      return false;
    }

    double du = (c * bb1 - b * bb2) / det;
    double dv = (a * bb2 - b * bb1) / det;
    if (!std::isfinite(du) || !std::isfinite(dv)) return false;

    const double step = std::hypot(du, dv);
    if (step > kSubPixMaxStepPx) {
      const double scale = kSubPixMaxStepPx / step;
      du *= scale;
      dv *= scale;
    }
    cur.x += du;
    cur.y += dv;

    if (du * du + dv * dv < kSubPixConvergenceEpsSqPx2) break;
  }

  *io_pt = cur;
  if (out_lambda_min != nullptr) *out_lambda_min = last_lmin;
  if (out_lambda_max != nullptr) *out_lambda_max = last_lmax;
  return true;
}

// Verifies that the refined point is a genuine chessboard X-junction with the
// exact alternating light/dark quadrant polarity required by corner (ic, ir).
bool VerifyChessboardSaddlePolarity(std::span<const uint8_t> gray, int width,
                                    int height, int stride, Vec2 corner_px,
                                    Vec2 ex_px, Vec2 ey_px, double margin_ratio,
                                    bool tl_square_is_white) noexcept {
  const double min_basis_px = std::min(Norm(ex_px), Norm(ey_px));
  if (!std::isfinite(min_basis_px) || min_basis_px < kMinLocalSquareSizePx) {
    return false;
  }

  // White quadrant sample fractions stay strictly inside the white quiet margin
  // between the chessboard corner and the adjacent ArUco marker border.
  const double min_frac =
      kWhiteQuadrantMinPixelOffsetPx / std::max(min_basis_px, 1.0);
  const double max_w_frac = kWhiteQuadrantMaxMarginFrac * margin_ratio;
  const double w1 = std::min(max_w_frac,
                             std::max(kWhiteQuadrantInnerFrac * margin_ratio,
                                      min_frac));
  const double w2 = std::min(max_w_frac,
                             std::max(kWhiteQuadrantOuterFrac * margin_ratio,
                                      w1));

  // Black squares are solid black, allowing slightly deeper interior samples.
  const double b1 = std::min(
      kBlackQuadrantMaxFrac,
      std::max(w1, std::min(kBlackQuadrantBaseFrac,
                            kWhiteQuadrantMaxMarginFrac * margin_ratio +
                                kBlackQuadrantExtraMarginFrac)));
  const double b2 = std::min(kBlackQuadrantMaxFrac,
                             b1 + kBlackQuadrantSpreadFrac);

  const auto sample_quadrant = [&](double sx, double sy, double d1, double d2,
                                   double* out_mean) noexcept -> bool {
    const std::array<Vec2, 3> offsets = {
        ex_px * (sx * d1) + ey_px * (sy * d1),
        ex_px * (sx * d1) + ey_px * (sy * d2),
        ex_px * (sx * d2) + ey_px * (sy * d1),
    };
    double sum = 0.0;
    for (const Vec2& off : offsets) {
      double val = 0.0;
      if (!SampleGrayBilinear(gray, width, height, stride, corner_px.x + off.x,
                              corner_px.y + off.y, &val)) {
        return false;
      }
      sum += val;
    }
    *out_mean = sum / static_cast<double>(offsets.size());
    return std::isfinite(*out_mean);
  };

  double q_tl = 0.0;
  double q_tr = 0.0;
  double q_br = 0.0;
  double q_bl = 0.0;
  const double tl_d1 = tl_square_is_white ? w1 : b1;
  const double tl_d2 = tl_square_is_white ? w2 : b2;
  const double tr_d1 = tl_square_is_white ? b1 : w1;
  const double tr_d2 = tl_square_is_white ? b2 : w2;

  if (!sample_quadrant(-1.0, -1.0, tl_d1, tl_d2, &q_tl) ||
      !sample_quadrant(+1.0, +1.0, tl_d1, tl_d2, &q_br) ||
      !sample_quadrant(+1.0, -1.0, tr_d1, tr_d2, &q_tr) ||
      !sample_quadrant(-1.0, +1.0, tr_d1, tr_d2, &q_bl)) {
    return false;
  }

  const double min_white =
      tl_square_is_white ? std::min(q_tl, q_br) : std::min(q_tr, q_bl);
  const double max_black =
      tl_square_is_white ? std::max(q_tr, q_bl) : std::max(q_tl, q_br);

  // Strict alternating polarity separation: mathematically impossible on any
  // linear intensity gradient or 1D step edge.
  return (min_white - max_black) >= kMinSaddleContrastGray;
}

bool RefineAndVerifyCorner(std::span<const uint8_t> gray, int width, int height,
                           int stride, Vec2 pred_px, Vec2 ex_px, Vec2 ey_px,
                           double margin_ratio, bool tl_square_is_white,
                           Vec2* out_refined_px) {
  if (out_refined_px == nullptr || !IsFinite(pred_px) || !IsFinite(ex_px) ||
      !IsFinite(ey_px)) {
    return false;
  }

  const double local_sq_px = 0.5 * (Norm(ex_px) + Norm(ey_px));
  const double min_basis_px = std::min(Norm(ex_px), Norm(ey_px));
  if (local_sq_px < kMinLocalSquareSizePx ||
      min_basis_px < kMinLocalSquareSizePx) {
    return false;
  }

  const double det_j = ex_px.x * ey_px.y - ey_px.x * ex_px.y;
  if (!std::isfinite(det_j) || det_j <= kLinearPivotEps) return false;
  const double inv_det = 1.0 / det_j;
  // Inverse 2x2 Jacobian mapping (du_px, dv_px) -> (dx_sq, dy_sq).
  const double jinv_00 = ey_px.y * inv_det;
  const double jinv_01 = -ey_px.x * inv_det;
  const double jinv_10 = -ex_px.y * inv_det;
  const double jinv_11 = ex_px.x * inv_det;

  const double pad_px = margin_ratio * min_basis_px;
  const double mask_thresh_sq =
      std::max(kSubPixMinMaskClearanceFrac * margin_ratio,
               kSubPixMarkerClearanceScale * margin_ratio -
                   kSubPixMaskGuardPx / std::max(min_basis_px, 1.0));
  const bool use_mask = mask_thresh_sq > 0.0;

  Vec2 cur = pred_px;
  double lmin = 0.0;
  double lmax = 0.0;

  // Stage 1: coarse lock-on when marker clearance allows a wider basin.
  if (pad_px >= kCoarseSubPixMinPadPx) {
    const int coarse_r =
        std::clamp(static_cast<int>(std::round(kCoarseSubPixWindowFrac *
                                               min_basis_px)),
                   kCoarseSubPixMinWindowRadiusPx,
                   kCoarseSubPixMaxWindowRadiusPx);
    Vec2 coarse_pt = cur;
    if (RunCornerSubPixStage(gray, width, height, stride, coarse_r,
                             kCoarseSubPixMaxIters, use_mask, jinv_00, jinv_01,
                             jinv_10, jinv_11, mask_thresh_sq, &coarse_pt,
                             &lmin, &lmax)) {
      const double max_drift = std::max(kSubPixMaxDriftFloorPx,
                                        kSubPixMaxDriftSquareFrac * local_sq_px);
      if (Dist(coarse_pt, pred_px) <= max_drift) {
        cur = coarse_pt;
      }
    }
  }

  // Stage 2: precision marker-clear cornerSubPix polish.
  const int fine_r =
      std::clamp(static_cast<int>(std::floor(kFineSubPixPadScale * pad_px)),
                 kFineSubPixMinWindowRadiusPx, kFineSubPixMaxWindowRadiusPx);
  const bool apply_fine_mask =
      use_mask &&
      (static_cast<double>(fine_r) >= pad_px - kSubPixMaskGuardPx - 1.0);

  if (!RunCornerSubPixStage(gray, width, height, stride, fine_r,
                            kFineSubPixMaxIters, apply_fine_mask, jinv_00,
                            jinv_01, jinv_10, jinv_11, mask_thresh_sq, &cur,
                            &lmin, &lmax)) {
    return false;
  }

  if (!IsFinite(cur) || cur.x < kMinRefinedCornerBorderMarginPx ||
      cur.y < kMinRefinedCornerBorderMarginPx ||
      cur.x > static_cast<double>(width - 1) - kMinRefinedCornerBorderMarginPx ||
      cur.y > static_cast<double>(height - 1) - kMinRefinedCornerBorderMarginPx) {
    return false;
  }

  const double max_drift = std::max(kSubPixMaxDriftFloorPx,
                                    kSubPixMaxDriftSquareFrac * local_sq_px);
  if (Dist(cur, pred_px) > max_drift) return false;

  if (!VerifyChessboardSaddlePolarity(gray, width, height, stride, cur, ex_px,
                                      ey_px, margin_ratio,
                                      tl_square_is_white)) {
    return false;
  }

  *out_refined_px = cur;
  return true;
}

double SmallestCovarianceEigenvalue(std::span<const Vec2> pts) noexcept {
  if (pts.size() < 3) return 0.0;
  Vec2 mean{};
  for (const Vec2& p : pts) mean = mean + p;
  const double inv_n = 1.0 / static_cast<double>(pts.size());
  mean = mean * inv_n;

  double cxx = 0.0;
  double cxy = 0.0;
  double cyy = 0.0;
  for (const Vec2& p : pts) {
    const double dx = p.x - mean.x;
    const double dy = p.y - mean.y;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  cxx *= inv_n;
  cxy *= inv_n;
  cyy *= inv_n;

  const double trace = cxx + cyy;
  const double disc =
      std::sqrt(std::max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy));
  return 0.5 * (trace - disc);
}

}  // namespace

bool ValidateCharucoBoardConfig(const CharucoBoardConfig& config,
                                std::string* error) {
  const auto fail = [&](std::string msg) -> bool {
    if (error != nullptr) *error = std::move(msg);
    return false;
  };

  if (config.squares_x < kMinCharucoSquares ||
      config.squares_x > kMaxCharucoSquares) {
    return fail("squares_x must be within [3, 20]");
  }
  if (config.squares_y < kMinCharucoSquares ||
      config.squares_y > kMaxCharucoSquares) {
    return fail("squares_y must be within [3, 20]");
  }
  if (!std::isfinite(config.square_size_m) || config.square_size_m <= 0.0) {
    return fail("square_size_m must be finite and positive");
  }
  if (!std::isfinite(config.marker_size_m) || config.marker_size_m <= 0.0 ||
      config.marker_size_m >
          config.square_size_m * kMaxCharucoMarkerToSquareRatio) {
    return fail("marker_size_m must be in (0, square_size_m * 0.95]");
  }
  const ArucoDictionarySpec dict_spec = GetArucoDictionarySpec(config.dictionary);
  if (dict_spec.marker_bits <= 0 || dict_spec.marker_count <= 0) {
    return fail("unsupported ArUco dictionary");
  }
  const int needed_markers = CharucoMarkerCount(
      config.squares_x, config.squares_y, config.legacy_pattern);
  if (needed_markers > dict_spec.marker_count) {
    return fail("board requires more markers than selected dictionary capacity");
  }
  return true;
}

bool IsCharucoMarkerSquare(int square_col, int square_row, int squares_y,
                           bool legacy_pattern) noexcept {
  if (!legacy_pattern) {
    // OpenCV 4.7+ standard: (0, 0) is always black; markers on odd (c + r).
    return ((square_col + square_row) & 1) == 1;
  }
  // OpenCV 3.x-4.6 / PhotonVision legacy: bottom-left (0, squares_y - 1) is
  // black, so markers occupy squares where (c + r + squares_y) is even.
  return ((square_col + square_row + squares_y) & 1) == 0;
}

int CharucoMarkerCount(int squares_x, int squares_y,
                       bool legacy_pattern) noexcept {
  if (squares_x <= 0 || squares_y <= 0) return 0;
  int count = 0;
  for (int r = 0; r < squares_y; ++r) {
    for (int c = 0; c < squares_x; ++c) {
      if (IsCharucoMarkerSquare(c, r, squares_y, legacy_pattern)) ++count;
    }
  }
  return count;
}

std::vector<CharucoMarkerLayout> BuildCharucoMarkerLayout(
    const CharucoBoardConfig& config) {
  if (!ValidateCharucoBoardConfig(config)) return {};

  const double s = config.square_size_m;
  const double pad = 0.5 * (config.square_size_m - config.marker_size_m);
  std::vector<CharucoMarkerLayout> markers;
  markers.reserve(static_cast<size_t>(
      CharucoMarkerCount(config.squares_x, config.squares_y,
                         config.legacy_pattern)));

  int32_t next_id = 0;
  for (int r = 0; r < config.squares_y; ++r) {
    for (int c = 0; c < config.squares_x; ++c) {
      if (!IsCharucoMarkerSquare(c, r, config.squares_y,
                                 config.legacy_pattern)) {
        continue;
      }
      const double x0 = static_cast<double>(c) * s + pad;
      const double x1 = static_cast<double>(c + 1) * s - pad;
      const double y0 = static_cast<double>(r) * s + pad;
      const double y1 = static_cast<double>(r + 1) * s - pad;

      markers.push_back(CharucoMarkerLayout{
          .marker_id = next_id++,
          .square_col = c,
          .square_row = r,
          .corners_m = {{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}},
      });
    }
  }
  return markers;
}

CharucoDetectionResult DetectCharucoBoard(std::span<const uint8_t> gray,
                                          int width, int height,
                                          const CharucoBoardConfig& config,
                                          int stride_bytes) {
  CharucoDetectionResult result{};
  result.squares_x = config.squares_x;
  result.squares_y = config.squares_y;

  std::string cfg_error;
  if (!ValidateCharucoBoardConfig(config, &cfg_error)) {
    result.reason = "invalid ChArUco config: " + cfg_error;
    return result;
  }

  if (width < kMinImageDimPx || height < kMinImageDimPx ||
      width > kMaxImageDimPx || height > kMaxImageDimPx) {
    result.reason = "image dimensions out of supported range";
    return result;
  }

  const int stride = (stride_bytes == 0) ? width : stride_bytes;
  if (stride < width) {
    result.reason = "stride_bytes smaller than image width";
    return result;
  }
  const size_t required_bytes =
      static_cast<size_t>(stride) * static_cast<size_t>(height);
  if (gray.size() < required_bytes) {
    result.reason = "Gray8 buffer smaller than width * height";
    return result;
  }

  const ArucoDictionarySpec dict_spec =
      GetArucoDictionarySpec(config.dictionary);
  const std::vector<CharucoMarkerLayout> board_markers =
      BuildCharucoMarkerLayout(config);

  // Stage 1: Multi-scale integral-image adaptive thresholding & marker decode.
  const std::vector<uint64_t> integral =
      BuildIntegralImage(gray, width, height, stride);
  const int min_dim = std::min(width, height);
  const std::array<int, 3> raw_radii = {
      std::clamp(min_dim / kAdaptiveWindowSmallDivisor,
                 kAdaptiveWindowSmallMinRadiusPx,
                 kAdaptiveWindowSmallMaxRadiusPx),
      std::clamp(min_dim / kAdaptiveWindowMidDivisor,
                 kAdaptiveWindowMidMinRadiusPx, kAdaptiveWindowMidMaxRadiusPx),
      std::clamp(min_dim / kAdaptiveWindowLargeDivisor,
                 kAdaptiveWindowLargeMinRadiusPx,
                 kAdaptiveWindowLargeMaxRadiusPx),
  };

  std::vector<int> radii;
  for (const int r : raw_radii) {
    if (std::find(radii.begin(), radii.end(), r) == radii.end()) {
      radii.push_back(r);
    }
  }

  std::vector<uint8_t> bin;
  std::vector<DetectedMarker> raw_markers;

  for (const int radius : radii) {
    AdaptiveThresholdDark(integral, gray, width, height, stride, radius, &bin);
    const std::vector<OuterContour> contours =
        TraceOuterDarkContours(bin, width, height);

    for (const OuterContour& contour : contours) {
      std::array<Vec2, 4> coarse_quad{};
      if (!FitConvexQuadToContour(contour, &coarse_quad)) continue;

      const std::array<Vec2, 4> refined_quad =
          RefineQuadCornersSubpixel(gray, width, height, stride, coarse_quad);

      DetectedMarker decoded{};
      if (!DecodeCandidateQuad(gray, width, height, stride, refined_quad,
                               config, dict_spec, board_markers, &decoded)) {
        continue;
      }

      // Merge detections of the same marker ID across scales at the same spot.
      bool merged = false;
      for (DetectedMarker& existing : raw_markers) {
        if (existing.marker_id != decoded.marker_id) continue;
        const double cluster_tol =
            kMarkerClusterDistPerimFrac *
            std::min(existing.perimeter_px, decoded.perimeter_px);
        if (Dist(existing.center_px, decoded.center_px) <= cluster_tol) {
          if (IsBetterMarkerDetection(decoded, existing)) {
            existing = decoded;
          }
          merged = true;
          break;
        }
      }
      if (!merged) {
        raw_markers.push_back(decoded);
      }
    }
  }

  // Stage 2: Filter markers for geometric board consistency.
  bool layout_contradiction = false;
  const std::vector<DetectedMarker> verified_markers = FilterConsistentMarkers(
      raw_markers, config.square_size_m, &layout_contradiction);
  result.markers_detected = static_cast<uint32_t>(verified_markers.size());

  if (layout_contradiction) {
    result.reason =
        "detected markers contradict configured board dimensions or "
        "legacy_pattern";
    return result;
  }

  if (verified_markers.size() < 2) {
    result.reason = "insufficient consistent ArUco markers detected";
    return result;
  }

  // Build square -> marker lookup table.
  std::vector<const DetectedMarker*> sq_grid(
      static_cast<size_t>(config.squares_x * config.squares_y), nullptr);
  for (const DetectedMarker& m : verified_markers) {
    sq_grid[static_cast<size_t>(m.square_row * config.squares_x +
                                m.square_col)] = &m;
  }

  // Stage 3: Marker-guided inner chessboard corner prediction, marker-clear
  // cornerSubPix refinement, and alternating-quadrant saddle verification.
  const int inner_cols = config.squares_x - 1;
  const int inner_rows = config.squares_y - 1;
  const double margin_ratio =
      0.5 * (1.0 - config.marker_size_m / config.square_size_m);

  std::vector<Vec2> obj_pts;
  std::vector<Vec2> img_pts;
  result.corners.reserve(static_cast<size_t>(inner_cols * inner_rows));

  for (int ir = 0; ir < inner_rows; ++ir) {
    for (int ic = 0; ic < inner_cols; ++ic) {
      const Vec2 obj_pt = {static_cast<double>(ic + 1) * config.square_size_m,
                           static_cast<double>(ir + 1) * config.square_size_m};

      // Collect directly adjacent detected markers among the 4 touching squares.
      std::array<const DetectedMarker*, 4> adj_markers{};
      size_t adj_count = 0;
      const std::array<std::pair<int, int>, 4> touching = {
          {{ic, ir}, {ic + 1, ir}, {ic + 1, ir + 1}, {ic, ir + 1}}};
      for (const auto [sc, sr] : touching) {
        const DetectedMarker* m =
            sq_grid[static_cast<size_t>(sr * config.squares_x + sc)];
        if (m != nullptr) adj_markers[adj_count++] = m;
      }

      Vec2 pred_px{};
      Vec2 ex_px{};
      Vec2 ey_px{};
      bool have_prediction = false;

      if (adj_count >= 1) {
        std::array<Vec2, 4> preds{};
        std::array<Vec2, 4> exs{};
        std::array<Vec2, 4> eys{};
        double sum_sq_px = 0.0;
        bool ok = true;
        for (size_t k = 0; k < adj_count; ++k) {
          if (!ApplyHomography(adj_markers[k]->h_board_to_img, obj_pt,
                               &preds[k]) ||
              !ComputeHomographySquareBasis(adj_markers[k]->h_board_to_img,
                                            obj_pt, config.square_size_m,
                                            &exs[k], &eys[k])) {
            ok = false;
            break;
          }
          sum_sq_px += 0.5 * (Norm(exs[k]) + Norm(eys[k]));
        }
        if (ok) {
          const double avg_sq_px = sum_sq_px / static_cast<double>(adj_count);
          bool agreed = true;
          for (size_t a = 0; a < adj_count && agreed; ++a) {
            for (size_t b = a + 1; b < adj_count; ++b) {
              if (Dist(preds[a], preds[b]) >
                  kMaxAdjacentMarkerDisagreementFrac * avg_sq_px) {
                agreed = false;
                break;
              }
            }
          }
          if (agreed) {
            for (size_t k = 0; k < adj_count; ++k) {
              pred_px = pred_px + preds[k];
              ex_px = ex_px + exs[k];
              ey_px = ey_px + eys[k];
            }
            const double inv_k = 1.0 / static_cast<double>(adj_count);
            pred_px = pred_px * inv_k;
            ex_px = ex_px * inv_k;
            ey_px = ey_px * inv_k;
            have_prediction = true;
          }
        }
      } else {
        // Conservative 1-hop extrapolation when >= 2 nearby markers agree
        // tightly via both individual and joint local homographies.
        std::vector<const DetectedMarker*> nearby;
        for (const DetectedMarker& m : verified_markers) {
          const int dc = std::max(0, std::max(ic - m.square_col,
                                              m.square_col - (ic + 1)));
          const int dr = std::max(0, std::max(ir - m.square_row,
                                              m.square_row - (ir + 1)));
          if (std::max(dc, dr) <= kExtrapolationMaxChebyshevSquares) {
            nearby.push_back(&m);
          }
        }
        if (nearby.size() >= kExtrapolationMinNearbyMarkers) {
          std::vector<Vec2> ind_preds;
          Vec2 mean_pred{};
          double sum_sq_px = 0.0;
          bool all_ok = true;
          for (const DetectedMarker* m : nearby) {
            Vec2 p{};
            Vec2 ex{};
            Vec2 ey{};
            if (!ApplyHomography(m->h_board_to_img, obj_pt, &p) ||
                !ComputeHomographySquareBasis(m->h_board_to_img, obj_pt,
                                              config.square_size_m, &ex, &ey)) {
              all_ok = false;
              break;
            }
            ind_preds.push_back(p);
            mean_pred = mean_pred + p;
            sum_sq_px += 0.5 * (Norm(ex) + Norm(ey));
          }
          if (all_ok) {
            const double inv_m = 1.0 / static_cast<double>(nearby.size());
            mean_pred = mean_pred * inv_m;
            const double avg_sq_px = sum_sq_px * inv_m;

            bool tight_agree = true;
            for (size_t a = 0; a < ind_preds.size() && tight_agree; ++a) {
              for (size_t b = a + 1; b < ind_preds.size(); ++b) {
                if (Dist(ind_preds[a], ind_preds[b]) >
                    kExtrapolationMaxAgreementFrac * avg_sq_px) {
                  tight_agree = false;
                  break;
                }
              }
            }
            if (tight_agree) {
              std::vector<Vec2> src_all;
              std::vector<Vec2> dst_all;
              src_all.reserve(nearby.size() * 4);
              dst_all.reserve(nearby.size() * 4);
              for (const DetectedMarker* m : nearby) {
                const CharucoMarkerLayout& lay =
                    board_markers[static_cast<size_t>(m->marker_id)];
                for (size_t j = 0; j < 4; ++j) {
                  src_all.push_back({lay.corners_m[j][0], lay.corners_m[j][1]});
                  dst_all.push_back(m->corners_px[j]);
                }
              }
              Homography3x3 h_local{};
              Vec2 local_pred{};
              Vec2 local_ex{};
              Vec2 local_ey{};
              if (ComputeHomography(src_all, dst_all, &h_local) &&
                  ApplyHomography(h_local, obj_pt, &local_pred) &&
                  ComputeHomographySquareBasis(h_local, obj_pt,
                                               config.square_size_m, &local_ex,
                                               &local_ey) &&
                  Dist(local_pred, mean_pred) <=
                      kExtrapolationLocalHomographyAgreeFrac * avg_sq_px) {
                pred_px = local_pred;
                ex_px = local_ex;
                ey_px = local_ey;
                have_prediction = true;
              }
            }
          }
        }
      }

      if (!have_prediction) continue;
      if (pred_px.x < kMinPredictedCornerBorderMarginPx ||
          pred_px.y < kMinPredictedCornerBorderMarginPx ||
          pred_px.x >
              static_cast<double>(width - 1) - kMinPredictedCornerBorderMarginPx ||
          pred_px.y > static_cast<double>(height - 1) -
                          kMinPredictedCornerBorderMarginPx) {
        continue;
      }

      const bool tl_is_white = IsCharucoMarkerSquare(
          ic, ir, config.squares_y, config.legacy_pattern);
      Vec2 refined_px{};
      if (!RefineAndVerifyCorner(gray, width, height, stride, pred_px, ex_px,
                                 ey_px, margin_ratio, tl_is_white,
                                 &refined_px)) {
        continue;
      }

      const int32_t corner_id = static_cast<int32_t>(ir * inner_cols + ic);
      result.corners.push_back(CharucoCorner{
          .corner_id = corner_id,
          .obj_x_m = obj_pt.x,
          .obj_y_m = obj_pt.y,
          .img_u_px = refined_px.x,
          .img_v_px = refined_px.y,
      });
      obj_pts.push_back(obj_pt);
      img_pts.push_back(refined_px);
    }
  }

  if (result.corners.size() < kMinCharucoDetectedCorners) {
    result.corners.clear();
    result.reason =
        "fewer than 6 verified inner chessboard corners detected";
    return result;
  }

  // Stage 4: Verify non-collinearity in both board and image planes.
  const double min_obj_var =
      (kMinBoardCornerSpreadSquareFrac * config.square_size_m) *
      (kMinBoardCornerSpreadSquareFrac * config.square_size_m);
  const double min_img_var = kMinImageCornerSpreadPx * kMinImageCornerSpreadPx;
  if (SmallestCovarianceEigenvalue(obj_pts) < min_obj_var ||
      SmallestCovarianceEigenvalue(img_pts) < min_img_var) {
    result.corners.clear();
    result.reason = "detected ChArUco corners are collinear or degenerate";
    return result;
  }

  result.found = true;
  return result;
}

}  // namespace vision
