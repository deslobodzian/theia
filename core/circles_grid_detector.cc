#include "core/circles_grid_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vision {
namespace {

// Image dimension bounds (aligned with repo-wide resolution caps).
constexpr uint32_t kMinImageDimPx = 32;
constexpr uint32_t kMaxImageDimPx = 16384;

// Multi-scale integral-image adaptive thresholding parameters.
// Medium scale is attempted first so normal calibration views finish in 1 pass;
// small/large scales handle distant/close boards and steep lighting gradients.
constexpr int kMedWindowDivisor = 14;
constexpr int kMinMedWindowRadiusPx = 15;
constexpr int kMaxMedWindowRadiusPx = 160;

constexpr int kSmallWindowDivisor = 32;
constexpr int kMinSmallWindowRadiusPx = 9;
constexpr int kMaxSmallWindowRadiusPx = 64;

constexpr int kLargeWindowDivisor = 6;
constexpr int kMinLargeWindowRadiusPx = 32;
constexpr int kMaxLargeWindowRadiusPx = 320;

// Adaptive local-mean contrast offsets (fraction of local mean, floored by
// an absolute luma delta so deep shadows still segment dark circles cleanly).
constexpr double kPrimaryContrastFraction = 0.14;
constexpr double kPrimaryMinContrastDeltaLuma = 10.0;
constexpr double kLowContrastFraction = 0.07;
constexpr double kLowContrastMinContrastDeltaLuma = 6.0;

// Connected-component blob geometric filtering thresholds.
constexpr int kMinBlobAreaPx = 12;
constexpr int kMinMaxAreaDivisor = 16;
constexpr double kMaxBlobAreaScaleFactor = 1.5;
constexpr double kMinCovEigenvaluePx2 = 0.35;
// Allows ellipses elongated up to 3.5:1 under ~50-65 deg tilt + fisheye while
// rejecting thin lines, scale bars, and text strokes.
constexpr double kMaxBlobAxisRatio = 3.5;
// Ratio of component area to covariance-equivalent ellipse area (pi*a*b = 4*pi*sqrt(det)).
// Rotation- and perspective-invariant; solid circles/ellipses are near 1.0,
// while rings, L-shapes, and letters fall well below 0.65.
constexpr double kMinEllipseFillRatio = 0.65;
constexpr double kMaxEllipseFillRatio = 1.35;
constexpr double kMinBlobContrastPrimaryLuma = 12.0;
constexpr double kMinBlobContrastLowLuma = 7.0;
// Centroid pixel must be genuinely dark relative to local background (rejects hollow rings).
constexpr double kMinCenterDarknessFraction = 0.45;
constexpr size_t kMaxFilteredBlobs = 600;

// Elliptical Mahalanobis background-plane & subpixel centroid refinement.
// For a uniform ellipse of semi-axes (a, b), covariance eigenvalues are (a^2/4, b^2/4),
// so Mahalanobis radius squared m2 = 4.0 lies on the ellipse boundary.
constexpr double kEllipseBoundaryM2 = 4.0;
constexpr double kCentroidInnerEllipseScale = 1.55;
constexpr double kCentroidMinPadPx = 2.5;
constexpr double kBgRingInnerEllipseScale = 1.65;
constexpr double kBgRingOuterEllipseScale = 2.25;
constexpr double kBgRingMinInnerPadPx = 2.0;
constexpr double kBgRingMinWidthPadPx = 2.5;
constexpr double kMaxAdaptiveBgOuterScale = 3.2;
constexpr double kMinBgRingScaleWidth = 0.3;
constexpr int kMinBgRingPixels = 6;
constexpr double kMinSafeBackgroundLuma = 16.0;
constexpr double kMaxLumaValue = 255.0;
constexpr double kMaxPlaneRampLuma = 128.0;
constexpr double kMinPlaneDeterminantScale = 1e-6;
constexpr double kMinCovDeterminantPx4 = 1e-9;
constexpr double kMinWeightSum = 1e-9;
constexpr double kCentroidNoiseFloorFraction = 0.15;
constexpr int kCentroidRefineIterations = 2;
constexpr double kMaxCentroidShiftRadiusFactor = 1.25;
constexpr double kMaxCompactnessPenalty = 0.5;
constexpr double kAxisRatioQualityWeight = 0.25;
constexpr size_t kInitialCandidateReserve = 128;
constexpr size_t kInitialBfsQueueReserve = 1024;

// Local neighborhood graph and staggered-lattice seed basis criteria.
constexpr size_t kNeighborSearchK = 12;
constexpr size_t kSeedNeighborK = 8;
constexpr double kMaxNeighborRadiusRatio = 1.65;
constexpr double kMinNeighborCenterDistFactor = 1.15;
constexpr double kMinStepLengthPx = 1e-6;
constexpr double kMinStepLengthSqPx2 = 1e-6;
// Sine of minimum angle between diagonal basis vectors (~25..155 deg, covering >60 deg tilt).
constexpr double kMinBasisSinAngle = 0.42;
constexpr double kMaxBasisLengthRatio = 2.4;
// Rejects non-primitive bases (e.g. (2s, 0), (0, 2s)) when another blob lies near a half-step.
constexpr double kMidpointOcclusionFrac = 0.32;
constexpr double kSeedSupportTolFrac = 0.36;
constexpr double kSeedAspectPenaltyWeight = 0.35;
constexpr double kSeedResidualRegularizer = 0.05;
constexpr size_t kMaxBasesPerSeed = 2;
constexpr size_t kMaxSeedsToTry = 32;

// Curvature-tolerant lattice growing tolerances and predictor weights.
constexpr double kParallelogramPredictorWeight = 3.0;
constexpr double kQuadraticPredictorWeight = 3.0;
constexpr double kAxisCornerPredictorWeight = 2.0;
constexpr double kLinearPredictorWeight = 1.0;
constexpr int kHighOrderPriorityMultiplier = 4;
constexpr double kGrowHighOrderTolFrac = 0.32;
constexpr double kGrowLinearTolFrac = 0.38;
constexpr double kGrowAmbiguityRatio = 0.60;
constexpr double kMaxAdjStepRatio = 1.60;
// cos(38.7 deg) — accommodates extreme fisheye curvature while rejecting abrupt jumps.
constexpr double kMinAdjStepCos = 0.78;
constexpr size_t kMaxExtraLatticeBlobs = 32;

// Exact shape extraction, wrong-dimension rejection, and topological verification.
// Since min(cols, rows) >= 3, any larger grid adds >= 3 lattice-consistent blobs and fails closed.
constexpr size_t kMaxTrimmableOutlierBlobs = 2;
constexpr double kOutlierRadiusDevFrac = 0.25;
constexpr double kOutlierContrastFrac = 0.50;
constexpr double kMaxGridStepRatio = 1.55;
constexpr double kMinGridStepCos = 0.80;
constexpr double kMaxInteriorCenterResidualFrac = 0.22;
constexpr double kEvenRowTieBreakEpsPx = 1.0;
constexpr double kResidualTieEpsilon = 1e-4;

// SplitMix64 golden-ratio hash constant for (p, q) lattice coordinate hashing.
constexpr uint64_t kLatticeHashMix = 0x9e3779b97f4a7c15ULL;
constexpr unsigned kLatticeHashShiftBits = 32;

struct Vec2 {
  double x{0.0};
  double y{0.0};
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
inline double Dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double Cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
inline double Norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
inline double Norm(Vec2 a) noexcept { return std::sqrt(Norm2(a)); }

struct Blob {
  double u_px{0.0};
  double v_px{0.0};
  double radius_px{0.0};
  double major_radius_px{0.0};
  double minor_radius_px{0.0};
  double area_px{0.0};
  double contrast_luma{0.0};
  double fill_ratio{0.0};
  double axis_ratio{1.0};
  double quality{0.0};
};

struct AdaptivePassConfig {
  int radius_px{0};
  double contrast_fraction{kPrimaryContrastFraction};
  double min_contrast_delta_luma{kPrimaryMinContrastDeltaLuma};
  double min_blob_contrast_luma{kMinBlobContrastPrimaryLuma};
};

// Hashable integer lattice coordinate (p, q).
struct LatticeCoord {
  int p{0};
  int q{0};
  bool operator==(const LatticeCoord& other) const noexcept {
    return p == other.p && q == other.q;
  }
};

struct LatticeCoordHash {
  size_t operator()(const LatticeCoord& c) const noexcept {
    const uint64_t up = static_cast<uint64_t>(static_cast<uint32_t>(c.p));
    const uint64_t uq = static_cast<uint64_t>(static_cast<uint32_t>(c.q));
    return static_cast<size_t>((up << kLatticeHashShiftBits) ^
                               (uq * kLatticeHashMix));
  }
};

// Computes 64-bit summed-area table of dimensions (width_px + 1) x (height_px + 1).
std::vector<uint64_t> ComputeIntegralImage(std::span<const uint8_t> gray_pixels,
                                           uint32_t width_px,
                                           uint32_t height_px,
                                           uint32_t stride_bytes) {
  const size_t iw = static_cast<size_t>(width_px) + 1;
  const size_t ih = static_cast<size_t>(height_px) + 1;
  std::vector<uint64_t> ii(iw * ih, 0);

  for (uint32_t y = 0; y < height_px; ++y) {
    const uint8_t* row =
        gray_pixels.data() + static_cast<size_t>(y) * stride_bytes;
    uint64_t* dst = ii.data() + static_cast<size_t>(y + 1) * iw;
    const uint64_t* prev = ii.data() + static_cast<size_t>(y) * iw;
    uint64_t row_sum = 0;
    for (uint32_t x = 0; x < width_px; ++x) {
      row_sum += row[x];
      dst[x + 1] = prev[x + 1] + row_sum;
    }
  }
  return ii;
}

// Bilinearly samples a Gray8 pixel at floating-point coordinates (u_px, v_px).
double SampleBilinearLuma(std::span<const uint8_t> gray_pixels,
                          uint32_t width_px, uint32_t height_px,
                          uint32_t stride_bytes, double u_px, double v_px) {
  if (!std::isfinite(u_px) || !std::isfinite(v_px)) {
    return 0.0;
  }
  const double clamped_u =
      std::clamp(u_px, 0.0, static_cast<double>(width_px - 1));
  const double clamped_v =
      std::clamp(v_px, 0.0, static_cast<double>(height_px - 1));
  const uint32_t x0 = static_cast<uint32_t>(clamped_u);
  const uint32_t y0 = static_cast<uint32_t>(clamped_v);
  const uint32_t x1 = std::min(x0 + 1, width_px - 1);
  const uint32_t y1 = std::min(y0 + 1, height_px - 1);
  const double fx = clamped_u - static_cast<double>(x0);
  const double fy = clamped_v - static_cast<double>(y0);

  const uint8_t* r0 =
      gray_pixels.data() + static_cast<size_t>(y0) * stride_bytes;
  const uint8_t* r1 =
      gray_pixels.data() + static_cast<size_t>(y1) * stride_bytes;
  const double v00 = static_cast<double>(r0[x0]);
  const double v10 = static_cast<double>(r0[x1]);
  const double v01 = static_cast<double>(r1[x0]);
  const double v11 = static_cast<double>(r1[x1]);

  const double top = v00 + fx * (v10 - v00);
  const double bot = v01 + fx * (v11 - v01);
  return top + fy * (bot - top);
}

// Solves a 3x3 symmetric linear system for a local illumination plane
// B(du, dv) = a0 + a1 * du + a2 * dv. Falls back to constant mean if degenerate.
struct BackgroundPlane {
  double a0{0.0};
  double a1{0.0};
  double a2{0.0};
  double mean_luma{0.0};
  int pixel_count{0};

  double Eval(double du_px, double dv_px) const noexcept {
    return a0 + a1 * du_px + a2 * dv_px;
  }
};

BackgroundPlane FitLocalBackgroundPlane(
    std::span<const uint8_t> gray_pixels, uint32_t width_px, uint32_t height_px,
    uint32_t stride_bytes, const std::vector<int32_t>& labels, double cx_px,
    double cy_px, double inv_sxx, double inv_sxy, double inv_syy,
    double major_r_px, double bg_in_scale, double bg_out_scale) {
  BackgroundPlane plane{};
  const int w = static_cast<int>(width_px);
  const int h = static_cast<int>(height_px);
  const int pad_px = static_cast<int>(std::ceil(bg_out_scale * major_r_px));
  const int x_min = std::max(0, static_cast<int>(std::floor(cx_px)) - pad_px);
  const int x_max =
      std::min(w - 1, static_cast<int>(std::ceil(cx_px)) + pad_px);
  const int y_min = std::max(0, static_cast<int>(std::floor(cy_px)) - pad_px);
  const int y_max =
      std::min(h - 1, static_cast<int>(std::ceil(cy_px)) + pad_px);

  const double m2_in = kEllipseBoundaryM2 * bg_in_scale * bg_in_scale;
  const double m2_out = kEllipseBoundaryM2 * bg_out_scale * bg_out_scale;

  double n = 0.0;
  double su = 0.0;
  double sv = 0.0;
  double suu = 0.0;
  double suv = 0.0;
  double svv = 0.0;
  double si = 0.0;
  double sui = 0.0;
  double svi = 0.0;

  for (int y = y_min; y <= y_max; ++y) {
    const double dv = static_cast<double>(y) - cy_px;
    const uint8_t* gray_row =
        gray_pixels.data() + static_cast<size_t>(y) * stride_bytes;
    const int32_t* label_row = labels.data() + static_cast<size_t>(y) * width_px;
    for (int x = x_min; x <= x_max; ++x) {
      if (label_row[x] != 0) {
        continue;
      }
      const double du = static_cast<double>(x) - cx_px;
      const double m2 = inv_sxx * du * du + 2.0 * inv_sxy * du * dv +
                        inv_syy * dv * dv;
      if (m2 < m2_in || m2 > m2_out) {
        continue;
      }
      const double luma = static_cast<double>(gray_row[x]);
      n += 1.0;
      su += du;
      sv += dv;
      suu += du * du;
      suv += du * dv;
      svv += dv * dv;
      si += luma;
      sui += du * luma;
      svi += dv * luma;
    }
  }

  plane.pixel_count = static_cast<int>(n);
  if (plane.pixel_count < kMinBgRingPixels) {
    return plane;
  }
  plane.mean_luma = si / n;
  plane.a0 = plane.mean_luma;
  plane.a1 = 0.0;
  plane.a2 = 0.0;

  // Symmetric 3x3 normal matrix determinant and Cramer solution.
  const double c00 = suu * svv - suv * suv;
  const double c01 = -(su * svv - sv * suv);
  const double c02 = su * suv - sv * suu;
  const double c11 = n * svv - sv * sv;
  const double c12 = -(n * suv - su * sv);
  const double c22 = n * suu - su * su;

  const double det = n * c00 + su * c01 + sv * c02;
  const double det_scale = n * (suu + 1.0) * (svv + 1.0);
  if (std::isfinite(det) && std::abs(det) > kMinPlaneDeterminantScale * det_scale) {
    const double inv_det = 1.0 / det;
    const double a0 = (c00 * si + c01 * sui + c02 * svi) * inv_det;
    const double a1 = (c01 * si + c11 * sui + c12 * svi) * inv_det;
    const double a2 = (c02 * si + c12 * sui + c22 * svi) * inv_det;
    const double max_ramp =
        (std::abs(a1) + std::abs(a2)) * std::max(major_r_px, 1.0);
    if (std::isfinite(a0) && std::isfinite(a1) && std::isfinite(a2) &&
        a0 >= 0.0 && a0 <= kMaxLumaValue && max_ramp <= kMaxPlaneRampLuma) {
      plane.a0 = a0;
      plane.a1 = a1;
      plane.a2 = a2;
    }
  }
  return plane;
}

// Extracts filtered dark circular/elliptical blobs using adaptive local-mean
// thresholding and local background-subtracted intensity-weighted centroids.
std::vector<Blob> ExtractBlobsForPass(
    std::span<const uint8_t> gray_pixels, uint32_t width_px, uint32_t height_px,
    uint32_t stride_bytes, const std::vector<uint64_t>& integral,
    const AdaptivePassConfig& pass, int max_blob_area_px,
    std::vector<int32_t>& labels, std::vector<int32_t>& bfs_queue) {
  const int w = static_cast<int>(width_px);
  const int h = static_cast<int>(height_px);
  const size_t iw = static_cast<size_t>(width_px) + 1;
  const int rad = pass.radius_px;

  labels.assign(static_cast<size_t>(width_px) * height_px, 0);

  // Stage 1: Integral-image adaptive local-mean thresholding (-1 = unvisited fg).
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - rad);
    const int y1 = std::min(h - 1, y + rad);
    const uint64_t* ii_top = integral.data() + static_cast<size_t>(y0) * iw;
    const uint64_t* ii_bot =
        integral.data() + static_cast<size_t>(y1 + 1) * iw;
    const uint8_t* gray_row =
        gray_pixels.data() + static_cast<size_t>(y) * stride_bytes;
    int32_t* label_row = labels.data() + static_cast<size_t>(y) * width_px;
    const int box_h = y1 - y0 + 1;

    for (int x = 0; x < w; ++x) {
      const int x0 = std::max(0, x - rad);
      const int x1 = std::min(w - 1, x + rad);
      const uint64_t box_sum =
          ii_bot[x1 + 1] - ii_top[x1 + 1] - ii_bot[x0] + ii_top[x0];
      const double box_count = static_cast<double>(box_h * (x1 - x0 + 1));
      const double local_mean = static_cast<double>(box_sum) / box_count;
      const double delta = std::max(pass.min_contrast_delta_luma,
                                    pass.contrast_fraction * local_mean);
      if (static_cast<double>(gray_row[x]) + delta < local_mean) {
        label_row[x] = -1;
      }
    }
  }

  // Stage 2: 4-connected component extraction & geometric moments.
  struct RawComponent {
    int32_t id{0};
    int area_px{0};
    double cx_px{0.0};
    double cy_px{0.0};
    double sxx{0.0};
    double sxy{0.0};
    double syy{0.0};
    double major_r_px{0.0};
    double minor_r_px{0.0};
    double radius_px{0.0};
    double fill_ratio{0.0};
    double axis_ratio{1.0};
  };

  std::vector<RawComponent> candidates;
  candidates.reserve(kInitialCandidateReserve);
  int32_t next_id = 1;

  for (int y = 0; y < h; ++y) {
    const size_t row_off = static_cast<size_t>(y) * width_px;
    for (int x = 0; x < w; ++x) {
      const int32_t start_idx = static_cast<int32_t>(row_off + x);
      if (labels[static_cast<size_t>(start_idx)] != -1) {
        continue;
      }

      const int32_t comp_id = next_id++;
      bfs_queue.clear();
      bfs_queue.push_back(start_idx);
      labels[static_cast<size_t>(start_idx)] = comp_id;

      int min_x = x;
      int max_x = x;
      int min_y = y;
      int max_y = y;
      const int ref_x = x;
      const int ref_y = y;
      double sum_dx = 0.0;
      double sum_dy = 0.0;
      double sum_dxx = 0.0;
      double sum_dxy = 0.0;
      double sum_dyy = 0.0;

      size_t head = 0;
      while (head < bfs_queue.size()) {
        const int32_t idx = bfs_queue[head++];
        const int px = idx % w;
        const int py = idx / w;

        min_x = std::min(min_x, px);
        max_x = std::max(max_x, px);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);

        const double dx = static_cast<double>(px - ref_x);
        const double dy = static_cast<double>(py - ref_y);
        sum_dx += dx;
        sum_dy += dy;
        sum_dxx += dx * dx;
        sum_dxy += dx * dy;
        sum_dyy += dy * dy;

        if (px > 0 && labels[static_cast<size_t>(idx - 1)] == -1) {
          labels[static_cast<size_t>(idx - 1)] = comp_id;
          bfs_queue.push_back(idx - 1);
        }
        if (px + 1 < w && labels[static_cast<size_t>(idx + 1)] == -1) {
          labels[static_cast<size_t>(idx + 1)] = comp_id;
          bfs_queue.push_back(idx + 1);
        }
        if (py > 0 && labels[static_cast<size_t>(idx - w)] == -1) {
          labels[static_cast<size_t>(idx - w)] = comp_id;
          bfs_queue.push_back(idx - w);
        }
        if (py + 1 < h && labels[static_cast<size_t>(idx + w)] == -1) {
          labels[static_cast<size_t>(idx + w)] = comp_id;
          bfs_queue.push_back(idx + w);
        }
      }

      const int area_px = static_cast<int>(bfs_queue.size());
      if (area_px < kMinBlobAreaPx || area_px > max_blob_area_px) {
        continue;
      }
      // Reject circles clipped by the image border (biased centroids).
      if (min_x <= 0 || min_y <= 0 || max_x >= w - 1 || max_y >= h - 1) {
        continue;
      }

      const double inv_area = 1.0 / static_cast<double>(area_px);
      const double mean_dx = sum_dx * inv_area;
      const double mean_dy = sum_dy * inv_area;
      const double sxx = std::max(sum_dxx * inv_area - mean_dx * mean_dx,
                                  kMinCovEigenvaluePx2);
      const double syy = std::max(sum_dyy * inv_area - mean_dy * mean_dy,
                                  kMinCovEigenvaluePx2);
      const double sxy = sum_dxy * inv_area - mean_dx * mean_dy;

      // Eigenvalues of 2x2 symmetric covariance matrix.
      const double trace = sxx + syy;
      const double diff = sxx - syy;
      const double disc = std::sqrt(std::max(0.0, diff * diff + 4.0 * sxy * sxy));
      const double lambda_max = std::max(0.5 * (trace + disc), kMinCovEigenvaluePx2);
      const double lambda_min = std::max(0.5 * (trace - disc), kMinCovEigenvaluePx2);

      const double axis_ratio = std::sqrt(lambda_max / lambda_min);
      if (!std::isfinite(axis_ratio) || axis_ratio > kMaxBlobAxisRatio) {
        continue;
      }

      const double ellipse_area_px =
          4.0 * std::numbers::pi * std::sqrt(lambda_max * lambda_min);
      const double fill_ratio = static_cast<double>(area_px) / ellipse_area_px;
      if (!std::isfinite(fill_ratio) || fill_ratio < kMinEllipseFillRatio ||
          fill_ratio > kMaxEllipseFillRatio) {
        continue;
      }

      RawComponent comp{};
      comp.id = comp_id;
      comp.area_px = area_px;
      comp.cx_px = static_cast<double>(ref_x) + mean_dx;
      comp.cy_px = static_cast<double>(ref_y) + mean_dy;
      comp.sxx = sxx;
      comp.sxy = sxy;
      comp.syy = syy;
      comp.major_r_px = 2.0 * std::sqrt(lambda_max);
      comp.minor_r_px = 2.0 * std::sqrt(lambda_min);
      comp.radius_px =
          std::sqrt(static_cast<double>(area_px) / std::numbers::pi);
      comp.fill_ratio = fill_ratio;
      comp.axis_ratio = axis_ratio;
      candidates.push_back(comp);
    }
  }

  // Stage 3: Local planar background subtraction + normalized intensity-weighted
  // subpixel centroid refinement + contrast/solidity verification.
  std::vector<Blob> blobs;
  blobs.reserve(candidates.size());

  for (const RawComponent& comp : candidates) {
    const double cov_det = comp.sxx * comp.syy - comp.sxy * comp.sxy;
    if (!std::isfinite(cov_det) || cov_det <= kMinCovDeterminantPx4) {
      continue;
    }
    const double inv_det = 1.0 / cov_det;
    const double inv_sxx = comp.syy * inv_det;
    const double inv_sxy = -comp.sxy * inv_det;
    const double inv_syy = comp.sxx * inv_det;

    const double safe_minor_r_px = std::max(comp.minor_r_px, 1.0);
    const double centroid_scale = std::min(
        kMaxAdaptiveBgOuterScale,
        std::max(kCentroidInnerEllipseScale,
                 1.0 + kCentroidMinPadPx / safe_minor_r_px));
    const double m2_inner =
        kEllipseBoundaryM2 * centroid_scale * centroid_scale;
    const double bg_in_scale = std::min(
        kMaxAdaptiveBgOuterScale - kMinBgRingScaleWidth,
        std::max(kBgRingInnerEllipseScale,
                 1.0 + kBgRingMinInnerPadPx / safe_minor_r_px));
    const double bg_out_scale = std::min(
        kMaxAdaptiveBgOuterScale,
        std::max(kBgRingOuterEllipseScale,
                 bg_in_scale + kBgRingMinWidthPadPx / safe_minor_r_px));

    double cur_u_px = comp.cx_px;
    double cur_v_px = comp.cy_px;
    double contrast_luma = 0.0;
    bool valid_centroid = false;

    for (int iter = 0; iter < kCentroidRefineIterations; ++iter) {
      const BackgroundPlane bg = FitLocalBackgroundPlane(
          gray_pixels, width_px, height_px, stride_bytes, labels, cur_u_px,
          cur_v_px, inv_sxx, inv_sxy, inv_syy, comp.major_r_px, bg_in_scale,
          bg_out_scale);
      if (bg.pixel_count < kMinBgRingPixels) {
        valid_centroid = false;
        break;
      }

      const int win_pad_px =
          static_cast<int>(std::ceil(centroid_scale * comp.major_r_px));
      const int x_min =
          std::max(0, static_cast<int>(std::floor(cur_u_px)) - win_pad_px);
      const int x_max =
          std::min(w - 1, static_cast<int>(std::ceil(cur_u_px)) + win_pad_px);
      const int y_min =
          std::max(0, static_cast<int>(std::floor(cur_v_px)) - win_pad_px);
      const int y_max =
          std::min(h - 1, static_cast<int>(std::ceil(cur_v_px)) + win_pad_px);

      // First scan: peak normalized darkness and interior luma contrast.
      double max_norm_dark = 0.0;
      double fg_luma_sum = 0.0;
      double bg_at_fg_sum = 0.0;
      int fg_count = 0;

      for (int y = y_min; y <= y_max; ++y) {
        const double dv = static_cast<double>(y) - cur_v_px;
        const uint8_t* gray_row =
            gray_pixels.data() + static_cast<size_t>(y) * stride_bytes;
        const int32_t* label_row =
            labels.data() + static_cast<size_t>(y) * width_px;
        for (int x = x_min; x <= x_max; ++x) {
          const int32_t lbl = label_row[x];
          if (lbl != 0 && lbl != comp.id) {
            continue;
          }
          const double du = static_cast<double>(x) - cur_u_px;
          const double m2 = inv_sxx * du * du + 2.0 * inv_sxy * du * dv +
                            inv_syy * dv * dv;
          if (m2 > m2_inner) {
            continue;
          }
          const double b_val =
              std::clamp(bg.Eval(du, dv), kMinSafeBackgroundLuma, kMaxLumaValue);
          const double luma = static_cast<double>(gray_row[x]);
          const double norm_dark = (b_val - luma) / b_val;
          if (norm_dark > max_norm_dark) {
            max_norm_dark = norm_dark;
          }
          if (lbl == comp.id) {
            fg_luma_sum += luma;
            bg_at_fg_sum += b_val;
            ++fg_count;
          }
        }
      }

      if (fg_count == 0 || max_norm_dark <= 0.0) {
        valid_centroid = false;
        break;
      }
      contrast_luma = (bg_at_fg_sum - fg_luma_sum) / static_cast<double>(fg_count);
      if (!std::isfinite(contrast_luma) ||
          contrast_luma < pass.min_blob_contrast_luma) {
        valid_centroid = false;
        break;
      }

      // Second scan: reflectance-normalized darkness weighted centroid.
      // Dividing by local background plane B(u, v) cancels multiplicative
      // illumination gradients across each dot.
      const double weight_floor = kCentroidNoiseFloorFraction * max_norm_dark;
      double sum_w = 0.0;
      double sum_wu = 0.0;
      double sum_wv = 0.0;

      for (int y = y_min; y <= y_max; ++y) {
        const double dv = static_cast<double>(y) - cur_v_px;
        const uint8_t* gray_row =
            gray_pixels.data() + static_cast<size_t>(y) * stride_bytes;
        const int32_t* label_row =
            labels.data() + static_cast<size_t>(y) * width_px;
        for (int x = x_min; x <= x_max; ++x) {
          const int32_t lbl = label_row[x];
          if (lbl != 0 && lbl != comp.id) {
            continue;
          }
          const double du = static_cast<double>(x) - cur_u_px;
          const double m2 = inv_sxx * du * du + 2.0 * inv_sxy * du * dv +
                            inv_syy * dv * dv;
          if (m2 > m2_inner) {
            continue;
          }
          const double b_val =
              std::clamp(bg.Eval(du, dv), kMinSafeBackgroundLuma, kMaxLumaValue);
          const double luma = static_cast<double>(gray_row[x]);
          const double weight = (b_val - luma) / b_val - weight_floor;
          if (weight > 0.0) {
            sum_w += weight;
            sum_wu += weight * static_cast<double>(x);
            sum_wv += weight * static_cast<double>(y);
          }
        }
      }

      if (!std::isfinite(sum_w) || sum_w <= kMinWeightSum) {
        valid_centroid = false;
        break;
      }
      const double next_u_px = sum_wu / sum_w;
      const double next_v_px = sum_wv / sum_w;
      const double shift_px =
          std::hypot(next_u_px - comp.cx_px, next_v_px - comp.cy_px);
      if (!std::isfinite(next_u_px) || !std::isfinite(next_v_px) ||
          shift_px > kMaxCentroidShiftRadiusFactor * comp.major_r_px) {
        valid_centroid = false;
        break;
      }

      // Final iteration: verify centroid itself is dark (rejects hollow rings).
      if (iter + 1 == kCentroidRefineIterations) {
        const double center_luma = SampleBilinearLuma(
            gray_pixels, width_px, height_px, stride_bytes, next_u_px,
            next_v_px);
        const double center_bg = std::clamp(
            bg.Eval(next_u_px - cur_u_px, next_v_px - cur_v_px),
            kMinSafeBackgroundLuma, kMaxLumaValue);
        if (center_bg - center_luma <
            kMinCenterDarknessFraction * contrast_luma) {
          valid_centroid = false;
          break;
        }
      }

      cur_u_px = next_u_px;
      cur_v_px = next_v_px;
      valid_centroid = true;
    }

    if (!valid_centroid) {
      continue;
    }

    Blob blob{};
    blob.u_px = cur_u_px;
    blob.v_px = cur_v_px;
    blob.radius_px = comp.radius_px;
    blob.major_radius_px = comp.major_r_px;
    blob.minor_radius_px = comp.minor_r_px;
    blob.area_px = static_cast<double>(comp.area_px);
    blob.contrast_luma = contrast_luma;
    blob.fill_ratio = comp.fill_ratio;
    blob.axis_ratio = comp.axis_ratio;
    const double compactness =
        1.0 - std::min(kMaxCompactnessPenalty, std::abs(1.0 - comp.fill_ratio));
    blob.quality = contrast_luma * compactness /
                   (1.0 + kAxisRatioQualityWeight * (comp.axis_ratio - 1.0));
    blobs.push_back(blob);
  }

  if (blobs.size() > kMaxFilteredBlobs) {
    std::nth_element(
        blobs.begin(), blobs.begin() + static_cast<std::ptrdiff_t>(kMaxFilteredBlobs),
        blobs.end(), [](const Blob& a, const Blob& b) {
          return a.quality > b.quality;
        });
    blobs.resize(kMaxFilteredBlobs);
  }
  return blobs;
}

inline bool RadiusCompatible(const Blob& a, const Blob& b) noexcept {
  const double r_min = std::min(a.radius_px, b.radius_px);
  const double r_max = std::max(a.radius_px, b.radius_px);
  return r_min > 0.0 && r_max <= kMaxNeighborRadiusRatio * r_min;
}

inline Vec2 BlobPos(const Blob& b) noexcept { return {b.u_px, b.v_px}; }

// Finds the nearest unused blob to `target` within `max_dist_px`, verifying
// size compatibility with `ref_radius_px` and unambiguous margin over runner-up.
int FindClosestCompatibleBlob(const std::vector<Blob>& blobs,
                              const std::vector<uint8_t>& used, Vec2 target,
                              double max_dist_px, double ref_radius_px,
                              double* out_dist_px = nullptr) {
  const double max_d2 = max_dist_px * max_dist_px;
  int best_idx = -1;
  double best_d2 = max_d2;
  double second_d2 = std::numeric_limits<double>::infinity();

  for (size_t i = 0; i < blobs.size(); ++i) {
    if (!used.empty() && used[i] != 0) {
      continue;
    }
    const double r_min = std::min(blobs[i].radius_px, ref_radius_px);
    const double r_max = std::max(blobs[i].radius_px, ref_radius_px);
    if (r_min <= 0.0 || r_max > kMaxNeighborRadiusRatio * r_min) {
      continue;
    }
    const double d2 = Norm2(BlobPos(blobs[i]) - target);
    if (d2 < best_d2) {
      second_d2 = best_d2;
      best_d2 = d2;
      best_idx = static_cast<int>(i);
    } else if (d2 < second_d2) {
      second_d2 = d2;
    }
  }

  if (best_idx < 0) {
    return -1;
  }
  // If a second compatible blob also lies inside the search disk, require a
  // clear proximity margin so lattice growing never guesses between two blobs.
  if (second_d2 < max_d2 &&
      best_d2 > kGrowAmbiguityRatio * kGrowAmbiguityRatio * second_d2) {
    return -1;
  }
  if (out_dist_px != nullptr) {
    *out_dist_px = std::sqrt(best_d2);
  }
  return best_idx;
}

bool HasBlobNear(const std::vector<Blob>& blobs, Vec2 pos, double radius_px,
                 int ignore_a, int ignore_b, int ignore_c) {
  const double r2 = radius_px * radius_px;
  for (size_t i = 0; i < blobs.size(); ++i) {
    const int idx = static_cast<int>(i);
    if (idx == ignore_a || idx == ignore_b || idx == ignore_c) {
      continue;
    }
    if (Norm2(BlobPos(blobs[i]) - pos) < r2) {
      return true;
    }
  }
  return false;
}

struct SeedBasis {
  int center_idx{-1};
  int nb_p_idx{-1};  // (1, 0)
  int nb_q_idx{-1};  // (0, 1)
  double score{0.0};
};

// Finds strong primitive local lattice basis seeds (center, +p, +q) with
// Cross(v_p, v_q) > 0, no midpoint occlusion, and strong local parallelogram/cross support.
std::vector<SeedBasis> FindSeedBases(const std::vector<Blob>& blobs) {
  const size_t n = blobs.size();
  std::vector<std::vector<int>> neighbors(n);

  for (size_t i = 0; i < n; ++i) {
    struct NbDist {
      int idx;
      double d2;
    };
    std::vector<NbDist> cands;
    cands.reserve(n);
    const Vec2 pi = BlobPos(blobs[i]);
    for (size_t j = 0; j < n; ++j) {
      if (i == j || !RadiusCompatible(blobs[i], blobs[j])) {
        continue;
      }
      const double min_d =
          kMinNeighborCenterDistFactor * (blobs[i].radius_px + blobs[j].radius_px);
      const double d2 = Norm2(BlobPos(blobs[j]) - pi);
      if (d2 >= min_d * min_d) {
        cands.push_back({static_cast<int>(j), d2});
      }
    }
    const size_t keep = std::min(kNeighborSearchK, cands.size());
    std::partial_sort(cands.begin(),
                      cands.begin() + static_cast<std::ptrdiff_t>(keep),
                      cands.end(),
                      [](const NbDist& a, const NbDist& b) { return a.d2 < b.d2; });
    neighbors[i].reserve(keep);
    for (size_t k = 0; k < keep; ++k) {
      neighbors[i].push_back(cands[k].idx);
    }
  }

  const std::vector<uint8_t> no_used;
  std::vector<SeedBasis> all_seeds;
  all_seeds.reserve(n * kMaxBasesPerSeed);

  for (size_t i = 0; i < n; ++i) {
    const size_t deg = std::min(kSeedNeighborK, neighbors[i].size());
    if (deg < 2) {
      continue;
    }
    const Vec2 p0 = BlobPos(blobs[i]);
    std::vector<SeedBasis> local_seeds;

    for (size_t a = 0; a < deg; ++a) {
      const int idx_a = neighbors[i][a];
      const Vec2 va = BlobPos(blobs[idx_a]) - p0;
      const double la = Norm(va);
      if (la <= kMinStepLengthPx) {
        continue;
      }
      for (size_t b = a + 1; b < deg; ++b) {
        const int idx_b = neighbors[i][b];
        const Vec2 vb = BlobPos(blobs[idx_b]) - p0;
        const double lb = Norm(vb);
        if (lb <= kMinStepLengthPx) {
          continue;
        }
        const double l_min = std::min(la, lb);
        const double l_max = std::max(la, lb);
        if (l_max > kMaxBasisLengthRatio * l_min) {
          continue;
        }

        // Enforce right-handed basis Cross(v1, v2) > 0.
        int p_idx = idx_a;
        int q_idx = idx_b;
        Vec2 v1 = va;
        Vec2 v2 = vb;
        double cross_val = Cross(v1, v2);
        if (cross_val < 0.0) {
          std::swap(p_idx, q_idx);
          std::swap(v1, v2);
          cross_val = -cross_val;
        }
        const double sin_ang = cross_val / (la * lb);
        if (sin_ang < kMinBasisSinAngle) {
          continue;
        }

        // Primitive lattice check: reject double-step or non-primitive bases
        // that skip over an intermediate blob at 0.5*v1, 0.5*v2, or 0.5*(v1+v2).
        const double mid_tol_px = kMidpointOcclusionFrac * l_min;
        if (HasBlobNear(blobs, p0 + 0.5 * v1, mid_tol_px, static_cast<int>(i),
                        p_idx, q_idx) ||
            HasBlobNear(blobs, p0 + 0.5 * v2, mid_tol_px, static_cast<int>(i),
                        p_idx, q_idx) ||
            HasBlobNear(blobs, p0 + 0.5 * (v1 + v2), mid_tol_px,
                        static_cast<int>(i), p_idx, q_idx)) {
          continue;
        }

        // Verify local parallelogram / cross support around the seed.
        const double tol_px = kSeedSupportTolFrac * l_min;
        const double ref_r = blobs[i].radius_px;
        double d_pp = 0.0;
        double d_mp = 0.0;
        double d_mq = 0.0;
        double d_pm = 0.0;
        double d_mpq = 0.0;
        const int idx_pp = FindClosestCompatibleBlob(
            blobs, no_used, p0 + v1 + v2, tol_px, ref_r, &d_pp);
        const int idx_mp = FindClosestCompatibleBlob(
            blobs, no_used, p0 - v1, tol_px, ref_r, &d_mp);
        const int idx_mq = FindClosestCompatibleBlob(
            blobs, no_used, p0 - v2, tol_px, ref_r, &d_mq);
        const int idx_pm = FindClosestCompatibleBlob(
            blobs, no_used, p0 + v1 - v2, tol_px, ref_r, &d_pm);
        const int idx_mpq = FindClosestCompatibleBlob(
            blobs, no_used, p0 - v1 + v2, tol_px, ref_r, &d_mpq);

        auto is_distinct = [&](int idx) {
          return idx >= 0 && idx != static_cast<int>(i) && idx != p_idx &&
                 idx != q_idx;
        };
        const bool has_pp = is_distinct(idx_pp);
        const bool has_mp = is_distinct(idx_mp);
        const bool has_mq = is_distinct(idx_mq);
        const bool has_pm = is_distinct(idx_pm);
        const bool has_mpq = is_distinct(idx_mpq);

        const int support_count =
            static_cast<int>(has_pp) + static_cast<int>(has_mp) +
            static_cast<int>(has_mq) + static_cast<int>(has_pm) +
            static_cast<int>(has_mpq);
        // Require either a full 2x2 parallelogram or a full + cross with >= 2 supports.
        if (support_count < 2 || (!has_pp && !(has_mp && has_mq))) {
          continue;
        }

        double residual_sum = 0.0;
        if (has_pp) residual_sum += d_pp / l_min;
        if (has_mp) residual_sum += d_mp / l_min;
        if (has_mq) residual_sum += d_mq / l_min;
        if (has_pm) residual_sum += d_pm / l_min;
        if (has_mpq) residual_sum += d_mpq / l_min;
        const double mean_res = residual_sum / static_cast<double>(support_count);

        // Prefer compact near-orthogonal bases with high support, low residual,
        // and high blob quality.
        const double shape_bonus =
            sin_ang / (1.0 + kSeedAspectPenaltyWeight * (l_max / l_min - 1.0));
        const double shortest_bonus =
            (Norm(BlobPos(blobs[neighbors[i][0]]) - p0) +
             Norm(BlobPos(blobs[neighbors[i][1]]) - p0)) /
            (la + lb);
        const double score =
            (static_cast<double>(support_count) + 1.0) * shape_bonus *
            shortest_bonus * (1.0 / (kSeedResidualRegularizer + mean_res)) *
            std::sqrt(std::max(1.0, blobs[i].quality));

        local_seeds.push_back({static_cast<int>(i), p_idx, q_idx, score});
      }
    }

    std::sort(local_seeds.begin(), local_seeds.end(),
              [](const SeedBasis& x, const SeedBasis& y) {
                return x.score > y.score;
              });
    const size_t keep_local = std::min(kMaxBasesPerSeed, local_seeds.size());
    for (size_t k = 0; k < keep_local; ++k) {
      all_seeds.push_back(local_seeds[k]);
    }
  }

  std::sort(all_seeds.begin(), all_seeds.end(),
            [](const SeedBasis& x, const SeedBasis& y) {
              return x.score > y.score;
            });
  return all_seeds;
}

using LatticeMap = std::unordered_map<LatticeCoord, int, LatticeCoordHash>;

struct Prediction {
  bool valid{false};
  Vec2 pos{};
  double local_step_px{0.0};
  double ref_radius_px{0.0};
  int high_order_count{0};
  int total_predictors{0};
};

// Predicts image coordinates for unplaced lattice site (p, q) using:
//  1) Direct (p, q) parallelogram predictors (weight 3)
//  2) 3-point quadratic extrapolation along p or q (weight 3)
//  3) 2-step axis-parallelogram predictors for degree-1 grid corners (weight 2)
//  4) 2-point linear extrapolation along p or q (weight 1)
Prediction PredictLatticeSite(const std::vector<Blob>& blobs,
                              const LatticeMap& grid, LatticeCoord coord) {
  Prediction pred{};
  auto lookup = [&](int p, int q) -> int {
    const auto it = grid.find({p, q});
    return it == grid.end() ? -1 : it->second;
  };

  Vec2 weighted_sum{0.0, 0.0};
  double weight_total = 0.0;
  double step_sum = 0.0;
  int step_count = 0;
  double radius_sum = 0.0;
  int radius_count = 0;

  // Gather radius from immediate 4-neighbors.
  static constexpr std::array<std::array<int, 2>, 4> kDirs4 = {{
      {1, 0}, {-1, 0}, {0, 1}, {0, -1},
  }};
  for (const auto& d : kDirs4) {
    const int nb = lookup(coord.p + d[0], coord.q + d[1]);
    if (nb >= 0) {
      radius_sum += blobs[static_cast<size_t>(nb)].radius_px;
      ++radius_count;
    }
  }

  auto add_pred = [&](Vec2 p_est, double weight, bool high_order,
                      double step_len_px) {
    weighted_sum = weighted_sum + weight * p_est;
    weight_total += weight;
    ++pred.total_predictors;
    if (high_order) {
      ++pred.high_order_count;
    }
    if (step_len_px > 0.0) {
      step_sum += step_len_px;
      ++step_count;
    }
  };

  // 1) Direct (p, q) parallelogram predictors in all 4 quadrants.
  static constexpr std::array<std::array<int, 2>, 4> kQuads = {{
      {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
  }};
  for (const auto& s : kQuads) {
    const int a = lookup(coord.p + s[0], coord.q);
    const int b = lookup(coord.p, coord.q + s[1]);
    const int c = lookup(coord.p + s[0], coord.q + s[1]);
    if (a >= 0 && b >= 0 && c >= 0) {
      const Vec2 pa = BlobPos(blobs[static_cast<size_t>(a)]);
      const Vec2 pb = BlobPos(blobs[static_cast<size_t>(b)]);
      const Vec2 pc = BlobPos(blobs[static_cast<size_t>(c)]);
      const double step = 0.5 * (Norm(pa - pc) + Norm(pb - pc));
      add_pred(pa + pb - pc, kParallelogramPredictorWeight, /*high_order=*/true,
               step);
    }
  }

  // 2) Quadratic & linear extrapolation along +/-p and +/-q.
  for (const auto& d : kDirs4) {
    const int i1 = lookup(coord.p + d[0], coord.q + d[1]);
    const int i2 = lookup(coord.p + 2 * d[0], coord.q + 2 * d[1]);
    if (i1 >= 0 && i2 >= 0) {
      const Vec2 p1 = BlobPos(blobs[static_cast<size_t>(i1)]);
      const Vec2 p2 = BlobPos(blobs[static_cast<size_t>(i2)]);
      const double step = Norm(p1 - p2);
      const int i3 = lookup(coord.p + 3 * d[0], coord.q + 3 * d[1]);
      if (i3 >= 0) {
        const Vec2 p3 = BlobPos(blobs[static_cast<size_t>(i3)]);
        add_pred(3.0 * p1 - 3.0 * p2 + p3, kQuadraticPredictorWeight,
                 /*high_order=*/true, step);
      } else {
        add_pred(2.0 * p1 - p2, kLinearPredictorWeight, /*high_order=*/false,
                 step);
      }
    }
  }

  // 3) 2-step axis-parallelogram predictors for degree-1 grid corners:
  //    e.g. (0, 0) = (1, -1) + (1, 1) - (2, 0).
  static constexpr std::array<std::array<int, 6>, 4> kAxisCornerQuads = {{
      {1, -1, 1, 1, 2, 0},
      {-1, -1, -1, 1, -2, 0},
      {-1, 1, 1, 1, 0, 2},
      {-1, -1, 1, -1, 0, -2},
  }};
  for (const auto& q : kAxisCornerQuads) {
    const int a = lookup(coord.p + q[0], coord.q + q[1]);
    const int b = lookup(coord.p + q[2], coord.q + q[3]);
    const int c = lookup(coord.p + q[4], coord.q + q[5]);
    if (a >= 0 && b >= 0 && c >= 0) {
      const Vec2 pa = BlobPos(blobs[static_cast<size_t>(a)]);
      const Vec2 pb = BlobPos(blobs[static_cast<size_t>(b)]);
      const Vec2 pc = BlobPos(blobs[static_cast<size_t>(c)]);
      // Sides of this axis-aligned parallelogram are 2*s; diagonal step is ~0.707 of that.
      const double step =
          0.5 * std::numbers::sqrt2 * 0.5 * (Norm(pa - pc) + Norm(pb - pc));
      add_pred(pa + pb - pc, kAxisCornerPredictorWeight, /*high_order=*/true,
               step);
      if (radius_count == 0) {
        radius_sum += 0.5 * (blobs[static_cast<size_t>(a)].radius_px +
                             blobs[static_cast<size_t>(b)].radius_px);
        ++radius_count;
      }
    }
  }

  if (weight_total <= 0.0 || step_count == 0 || radius_count == 0) {
    return pred;
  }

  pred.valid = true;
  pred.pos = (1.0 / weight_total) * weighted_sum;
  pred.local_step_px = step_sum / static_cast<double>(step_count);
  pred.ref_radius_px = radius_sum / static_cast<double>(radius_count);
  return pred;
}

// Verifies local step continuity when placing `blob_idx` at `coord`.
bool IsPlacementLocallyConsistent(const std::vector<Blob>& blobs,
                                  const LatticeMap& grid, LatticeCoord coord,
                                  int blob_idx) {
  const Vec2 p_new = BlobPos(blobs[static_cast<size_t>(blob_idx)]);
  auto lookup = [&](int p, int q) -> int {
    const auto it = grid.find({p, q});
    return it == grid.end() ? -1 : it->second;
  };

  static constexpr std::array<std::array<int, 2>, 4> kDirs4 = {{
      {1, 0}, {-1, 0}, {0, 1}, {0, -1},
  }};
  for (const auto& d : kDirs4) {
    const int nb1 = lookup(coord.p + d[0], coord.q + d[1]);
    if (nb1 < 0) {
      continue;
    }
    const Vec2 step_new = BlobPos(blobs[static_cast<size_t>(nb1)]) - p_new;
    const double len_new = Norm(step_new);
    if (len_new <= kMinStepLengthPx) {
      return false;
    }

    // Compare against continuation step along the same axis if present.
    const int nb2 = lookup(coord.p + 2 * d[0], coord.q + 2 * d[1]);
    if (nb2 >= 0) {
      const Vec2 step_ref = BlobPos(blobs[static_cast<size_t>(nb2)]) -
                            BlobPos(blobs[static_cast<size_t>(nb1)]);
      const double len_ref = Norm(step_ref);
      if (len_ref <= kMinStepLengthPx) {
        return false;
      }
      const double ratio = std::max(len_new, len_ref) / std::min(len_new, len_ref);
      const double cos_ang = Dot(step_new, step_ref) / (len_new * len_ref);
      if (ratio > kMaxAdjStepRatio || cos_ang < kMinAdjStepCos) {
        return false;
      }
    }

    // Compare against adjacent parallel step shifted by orthogonal axis.
    const int od_p = d[1];
    const int od_q = -d[0];
    for (int sign : {-1, 1}) {
      const int par0 = lookup(coord.p + sign * od_p, coord.q + sign * od_q);
      const int par1 =
          lookup(coord.p + d[0] + sign * od_p, coord.q + d[1] + sign * od_q);
      if (par0 >= 0 && par1 >= 0) {
        const Vec2 step_par = BlobPos(blobs[static_cast<size_t>(par1)]) -
                              BlobPos(blobs[static_cast<size_t>(par0)]);
        const double len_par = Norm(step_par);
        if (len_par <= kMinStepLengthPx) {
          return false;
        }
        const double ratio =
            std::max(len_new, len_par) / std::min(len_new, len_par);
        const double cos_ang = Dot(step_new, step_par) / (len_new * len_par);
        if (ratio > kMaxAdjStepRatio || cos_ang < kMinAdjStepCos) {
          return false;
        }
      }
    }
  }
  return true;
}

// Grows a connected (p, q) lattice component from a validated seed basis.
LatticeMap GrowLatticeFromSeed(const std::vector<Blob>& blobs,
                               const SeedBasis& seed, size_t max_nodes) {
  LatticeMap grid;
  grid.reserve(max_nodes * 2);
  std::vector<uint8_t> used(blobs.size(), 0);

  auto place = [&](LatticeCoord c, int idx) {
    grid[c] = idx;
    used[static_cast<size_t>(idx)] = 1;
  };

  place({0, 0}, seed.center_idx);
  place({1, 0}, seed.nb_p_idx);
  place({0, 1}, seed.nb_q_idx);

  // Immediately place validated immediate seed neighbors so parallelogram and
  // linear predictors are active right away.
  const Vec2 p0 = BlobPos(blobs[static_cast<size_t>(seed.center_idx)]);
  const Vec2 v1 = BlobPos(blobs[static_cast<size_t>(seed.nb_p_idx)]) - p0;
  const Vec2 v2 = BlobPos(blobs[static_cast<size_t>(seed.nb_q_idx)]) - p0;
  const double l_min = std::min(Norm(v1), Norm(v2));
  const double tol_px = kSeedSupportTolFrac * l_min;
  const double ref_r = blobs[static_cast<size_t>(seed.center_idx)].radius_px;

  struct InitialTry {
    LatticeCoord coord;
    Vec2 pos;
  };
  const std::array<InitialTry, 5> init_tries = {{
      {{1, 1}, p0 + v1 + v2},
      {{-1, 0}, p0 - v1},
      {{0, -1}, p0 - v2},
      {{1, -1}, p0 + v1 - v2},
      {{-1, 1}, p0 - v1 + v2},
  }};
  for (const auto& t : init_tries) {
    const int idx =
        FindClosestCompatibleBlob(blobs, used, t.pos, tol_px, ref_r);
    if (idx >= 0 && IsPlacementLocallyConsistent(blobs, grid, t.coord, idx)) {
      place(t.coord, idx);
    }
  }

  // Frontier priority queue: always expand highest-confidence predicted site first
  // so dense interior grows via parallelogram/quadratic predictors before corners.
  struct FrontierItem {
    int priority{0};
    int dist_origin{0};
    LatticeCoord coord{};
    bool operator<(const FrontierItem& o) const noexcept {
      if (priority != o.priority) {
        return priority < o.priority;
      }
      return dist_origin > o.dist_origin;
    }
  };

  std::priority_queue<FrontierItem> pq;
  auto push_neighbors = [&](LatticeCoord base) {
    static constexpr std::array<std::array<int, 2>, 4> kDirs4 = {{
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
    }};
    for (const auto& d : kDirs4) {
      const LatticeCoord nb{base.p + d[0], base.q + d[1]};
      if (grid.contains(nb)) {
        continue;
      }
      const Prediction pred = PredictLatticeSite(blobs, grid, nb);
      if (!pred.valid) {
        continue;
      }
      const int prio =
          pred.high_order_count * kHighOrderPriorityMultiplier +
          pred.total_predictors;
      pq.push({prio, std::abs(nb.p) + std::abs(nb.q), nb});
    }
  };

  for (const auto& [coord, _] : grid) {
    push_neighbors(coord);
  }

  while (!pq.empty() && grid.size() < max_nodes) {
    const FrontierItem item = pq.top();
    pq.pop();
    if (grid.contains(item.coord)) {
      continue;
    }
    const Prediction pred = PredictLatticeSite(blobs, grid, item.coord);
    if (!pred.valid) {
      continue;
    }
    const double tol_frac =
        pred.high_order_count > 0 ? kGrowHighOrderTolFrac : kGrowLinearTolFrac;
    const int candidate = FindClosestCompatibleBlob(
        blobs, used, pred.pos, tol_frac * pred.local_step_px,
        pred.ref_radius_px);
    if (candidate < 0) {
      continue;
    }
    if (!IsPlacementLocallyConsistent(blobs, grid, item.coord, candidate)) {
      continue;
    }
    place(item.coord, candidate);
    push_neighbors(item.coord);
  }

  // Final frontier sweep: re-check all unplaced 4-neighbors once the dense
  // interior is complete so degree-1 corners benefit from 2-step axis
  // parallelogram and 3-point quadratic predictors regardless of expansion order.
  bool added_any = true;
  while (added_any && grid.size() < max_nodes) {
    added_any = false;
    std::vector<LatticeCoord> frontier;
    frontier.reserve(grid.size() * 2);
    static constexpr std::array<std::array<int, 2>, 4> kDirs4 = {{
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
    }};
    for (const auto& [coord, _] : grid) {
      for (const auto& d : kDirs4) {
        const LatticeCoord nb{coord.p + d[0], coord.q + d[1]};
        if (!grid.contains(nb)) {
          frontier.push_back(nb);
        }
      }
    }
    for (const LatticeCoord& nb : frontier) {
      if (grid.size() >= max_nodes || grid.contains(nb)) {
        continue;
      }
      const Prediction pred = PredictLatticeSite(blobs, grid, nb);
      if (!pred.valid) {
        continue;
      }
      const double tol_frac =
          pred.high_order_count > 0 ? kGrowHighOrderTolFrac : kGrowLinearTolFrac;
      const int candidate = FindClosestCompatibleBlob(
          blobs, used, pred.pos, tol_frac * pred.local_step_px,
          pred.ref_radius_px);
      if (candidate >= 0 &&
          IsPlacementLocallyConsistent(blobs, grid, nb, candidate)) {
        place(nb, candidate);
        added_any = true;
      }
    }
  }

  return grid;
}

// All 20 unimodular integer matrices M in SL(2, Z) with entries in {-1, 0, 1}
// and det(M) = +1. Covers all 4 right-handed 90-deg rotations plus 1-step
// lattice shears that can arise under >50 deg perspective foreshortening.
struct Unimodular2x2 {
  int a, b, c, d;
};

constexpr std::array<Unimodular2x2, 20> kSmallSl2Z = {{
    // 4 pure rotations (tried first).
    {1, 0, 0, 1},
    {0, -1, 1, 0},
    {-1, 0, 0, -1},
    {0, 1, -1, 0},
    // 16 single-step shears preserving orientation (det = +1).
    {1, 1, 0, 1},
    {1, -1, 0, 1},
    {1, 0, 1, 1},
    {1, 0, -1, 1},
    {-1, 1, 0, -1},
    {-1, -1, 0, -1},
    {-1, 0, 1, -1},
    {-1, 0, -1, -1},
    {0, -1, 1, 1},
    {0, -1, 1, -1},
    {1, -1, 1, 0},
    {-1, -1, 1, 0},
    {0, 1, -1, 1},
    {0, 1, -1, -1},
    {1, 1, -1, 0},
    {-1, 1, -1, 0},
}};

constexpr bool AllSmallSl2ZHaveUnitDet() {
  for (const Unimodular2x2& m : kSmallSl2Z) {
    if (m.a * m.d - m.b * m.c != 1) {
      return false;
    }
  }
  return true;
}
static_assert(AllSmallSl2ZHaveUnitDet(),
              "All unimodular lattice transforms must preserve orientation (det == +1)");

// Verifies right-handedness, non-self-intersection, local step smoothness,
// and staggered interior-center consistency across the full matched grid.
// Outputs mean normalized interior residual in `*out_mean_residual`.
bool VerifyMatchedGridTopology(const std::vector<Blob>& blobs,
                               const std::vector<int>& matched, int cols,
                               int rows, double* out_mean_residual) {
  auto at = [&](int c, int r) -> Vec2 {
    return BlobPos(blobs[static_cast<size_t>(matched[static_cast<size_t>(r * cols + c)])]);
  };

  // 1) Finiteness and uniqueness.
  std::vector<int> sorted_ids = matched;
  std::sort(sorted_ids.begin(), sorted_ids.end());
  for (size_t i = 0; i < sorted_ids.size(); ++i) {
    const int id = sorted_ids[i];
    if (id < 0 || static_cast<size_t>(id) >= blobs.size()) {
      return false;
    }
    if (i > 0 && sorted_ids[i] == sorted_ids[i - 1]) {
      return false;
    }
    const Vec2 p = BlobPos(blobs[static_cast<size_t>(id)]);
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return false;
    }
  }

  // 2) Global right-handedness and non-folded topology across every cell.
  // In canonical coordinates: e_x = (+2, 0), d_down = (+1,+1) or (-1,+1),
  // d_up = (+1,+1) or (-1,+1). Cross(e_x, d) = +2 > 0 everywhere.
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols - 1; ++c) {
      const Vec2 ex = at(c + 1, r) - at(c, r);
      if (Norm2(ex) <= kMinStepLengthSqPx2) {
        return false;
      }
      if (r + 1 < rows) {
        const Vec2 d_down = at(c, r + 1) - at(c, r);
        if (Cross(ex, d_down) <= 0.0) {
          return false;
        }
        const Vec2 d_down_next = at(c + 1, r + 1) - at(c + 1, r);
        if (Cross(ex, d_down_next) <= 0.0) {
          return false;
        }
      }
      if (r > 0) {
        const Vec2 d_up = at(c, r) - at(c, r - 1);
        if (Cross(ex, d_up) <= 0.0) {
          return false;
        }
      }
    }
  }

  // 3) Smoothness along horizontal rows (c -> c+1 -> c+2).
  auto check_step_pair = [](Vec2 s1, Vec2 s2) -> bool {
    const double l1 = Norm(s1);
    const double l2 = Norm(s2);
    if (l1 <= kMinStepLengthPx || l2 <= kMinStepLengthPx) {
      return false;
    }
    const double ratio = std::max(l1, l2) / std::min(l1, l2);
    const double cos_ang = Dot(s1, s2) / (l1 * l2);
    return ratio <= kMaxGridStepRatio && cos_ang >= kMinGridStepCos;
  };

  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c + 2 < cols; ++c) {
      if (!check_step_pair(at(c + 1, r) - at(c, r),
                           at(c + 2, r) - at(c + 1, r))) {
        return false;
      }
    }
  }

  // 4) Smoothness along same-parity vertical columns (r -> r+2 -> r+4).
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r + 4 < rows; ++r) {
      if (!check_step_pair(at(c, r + 2) - at(c, r),
                           at(c, r + 4) - at(c, r + 2))) {
        return false;
      }
    }
  }

  // 5) Smoothness along diagonal lines (+1, +1) and (-1, +1) — also covers 3x3 grids.
  for (int r = 0; r + 2 < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int c1_pos = c + (r & 1);
      const int c2_pos = c + 1;
      if (c1_pos < cols && c2_pos < cols) {
        if (!check_step_pair(at(c1_pos, r + 1) - at(c, r),
                             at(c2_pos, r + 2) - at(c1_pos, r + 1))) {
          return false;
        }
      }
      const int c1_neg = c - 1 + (r & 1);
      const int c2_neg = c - 1;
      if (c1_neg >= 0 && c2_neg >= 0) {
        if (!check_step_pair(at(c1_neg, r + 1) - at(c, r),
                             at(c2_neg, r + 2) - at(c1_neg, r + 1))) {
          return false;
        }
      }
    }
  }

  // 6) Staggered interior-center consistency: every interior circle must sit
  //    close to the midpoint of its 4 diagonal neighbors.
  double residual_sum = 0.0;
  int interior_count = 0;
  for (int r = 1; r < rows - 1; ++r) {
    const bool odd_row = (r & 1) != 0;
    const int c_start = odd_row ? 0 : 1;
    const int c_end = odd_row ? (cols - 1) : cols;
    for (int c = c_start; c < c_end; ++c) {
      const int c_left = odd_row ? c : (c - 1);
      const int c_right = odd_row ? (c + 1) : c;
      const Vec2 tl = at(c_left, r - 1);
      const Vec2 tr = at(c_right, r - 1);
      const Vec2 bl = at(c_left, r + 1);
      const Vec2 br = at(c_right, r + 1);
      const Vec2 center_pred = 0.25 * (tl + tr + bl + br);
      const double local_step =
          0.25 * (Norm(tr - tl) + Norm(br - bl) + Norm(bl - tl) + Norm(br - tr));
      if (local_step <= kMinStepLengthPx) {
        return false;
      }
      const double norm_res = Norm(at(c, r) - center_pred) / local_step;
      if (!std::isfinite(norm_res) ||
          norm_res > kMaxInteriorCenterResidualFrac) {
        return false;
      }
      residual_sum += norm_res;
      ++interior_count;
    }
  }

  if (out_mean_residual != nullptr) {
    *out_mean_residual =
        interior_count > 0 ? (residual_sum / static_cast<double>(interior_count))
                           : 0.0;
  }
  return true;
}

struct GridMatchCandidate {
  bool matched{false};
  bool oversized_grid_detected{false};
  std::vector<int> blob_indices;  // row-major r * cols + c
  double mean_residual{std::numeric_limits<double>::infinity()};
  double mean_contrast{0.0};
};

// Attempts to extract an exact canonical (cols x rows) asymmetric circles grid
// from a grown (p, q) lattice component by testing all 20 small SL(2, Z) bases.
GridMatchCandidate ExtractCanonicalGrid(const std::vector<Blob>& blobs,
                                        const LatticeMap& grid, int cols,
                                        int rows) {
  GridMatchCandidate best{};
  const size_t expected_count = static_cast<size_t>(cols * rows);
  if (grid.size() < expected_count) {
    return best;
  }
  const size_t extra_count = grid.size() - expected_count;
  if (extra_count > kMaxTrimmableOutlierBlobs) {
    best.oversized_grid_detected = true;
    return best;
  }

  struct TransformedNode {
    int x{0};
    int y{0};
    int blob_idx{-1};
  };
  std::vector<TransformedNode> nodes;
  nodes.reserve(grid.size());

  const int target_span_x = 2 * cols - 1;
  const int target_span_y = rows - 1;

  for (const Unimodular2x2& m : kSmallSl2Z) {
    nodes.clear();
    int min_x = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int min_y = std::numeric_limits<int>::max();
    int max_y = std::numeric_limits<int>::min();

    for (const auto& [coord, blob_idx] : grid) {
      const int p2 = m.a * coord.p + m.b * coord.q;
      const int q2 = m.c * coord.p + m.d * coord.q;
      const int x = p2 - q2;
      const int y = p2 + q2;
      min_x = std::min(min_x, x);
      max_x = std::max(max_x, x);
      min_y = std::min(min_y, y);
      max_y = std::max(max_y, y);
      nodes.push_back({x, y, blob_idx});
    }

    if (max_x - min_x < target_span_x || max_y - min_y < target_span_y) {
      continue;
    }

    // Slide candidate origin (x0, y0) with x0 === y0 (mod 2). For exact-size
    // lattices (extra_count == 0), this checks only (min_x, min_y).
    for (int y0 = min_y; y0 <= max_y - target_span_y; ++y0) {
      for (int x0 = min_x; x0 <= max_x - target_span_x; ++x0) {
        if (((x0 ^ y0) & 1) != 0) {
          continue;
        }
        std::vector<int> matched(expected_count, -1);
        std::vector<int> extras;
        extras.reserve(extra_count);
        size_t filled = 0;
        bool conflict = false;

        for (const TransformedNode& node : nodes) {
          const int rx = node.x - x0;
          const int ry = node.y - y0;
          if (rx >= 0 && rx <= target_span_x && ry >= 0 && ry <= target_span_y) {
            if (((rx ^ ry) & 1) != 0) {
              conflict = true;
              break;
            }
            const int c = (rx - (ry & 1)) / 2;
            const size_t slot = static_cast<size_t>(ry * cols + c);
            if (matched[slot] != -1) {
              conflict = true;
              break;
            }
            matched[slot] = node.blob_idx;
            ++filled;
          } else {
            extras.push_back(node.blob_idx);
          }
        }

        if (conflict || filled != expected_count) {
          continue;
        }

        // If 1-2 extra blobs attached to the boundary, only allow trimming if
        // they are clearly anomalous outliers (not clean grid circles).
        if (!extras.empty()) {
          std::vector<double> radii;
          std::vector<double> contrasts;
          radii.reserve(expected_count);
          contrasts.reserve(expected_count);
          for (int id : matched) {
            radii.push_back(blobs[static_cast<size_t>(id)].radius_px);
            contrasts.push_back(blobs[static_cast<size_t>(id)].contrast_luma);
          }
          std::nth_element(radii.begin(), radii.begin() + radii.size() / 2,
                           radii.end());
          std::nth_element(contrasts.begin(),
                           contrasts.begin() + contrasts.size() / 2,
                           contrasts.end());
          const double med_r = radii[radii.size() / 2];
          const double med_c = contrasts[contrasts.size() / 2];

          bool all_extras_anomalous = true;
          for (int ex_id : extras) {
            const Blob& eb = blobs[static_cast<size_t>(ex_id)];
            const bool radius_outlier =
                std::abs(eb.radius_px - med_r) > kOutlierRadiusDevFrac * med_r;
            const bool contrast_outlier =
                eb.contrast_luma < kOutlierContrastFrac * med_c;
            if (!radius_outlier && !contrast_outlier) {
              all_extras_anomalous = false;
              break;
            }
          }
          if (!all_extras_anomalous) {
            best.oversized_grid_detected = true;
            continue;
          }
        }

        double mean_residual = 0.0;
        if (!VerifyMatchedGridTopology(blobs, matched, cols, rows,
                                       &mean_residual)) {
          continue;
        }

        // For even `rows`, a 180-deg rotation maps the pattern onto itself while
        // preserving right-handedness and parity. Break the 180-deg symmetry
        // deterministically so (0, 0) lies toward the top-left of the grid.
        if ((rows & 1) == 0) {
          const Vec2 p_first = BlobPos(blobs[static_cast<size_t>(matched.front())]);
          const Vec2 p_last = BlobPos(blobs[static_cast<size_t>(matched.back())]);
          const bool should_flip =
              (p_first.y > p_last.y + kEvenRowTieBreakEpsPx) ||
              (std::abs(p_first.y - p_last.y) <= kEvenRowTieBreakEpsPx &&
               p_first.x > p_last.x);
          if (should_flip) {
            std::reverse(matched.begin(), matched.end());
          }
        }

        double contrast_sum = 0.0;
        for (int id : matched) {
          contrast_sum += blobs[static_cast<size_t>(id)].contrast_luma;
        }
        const double mean_contrast =
            contrast_sum / static_cast<double>(expected_count);

        if (!best.matched ||
            mean_residual < best.mean_residual - kResidualTieEpsilon ||
            (std::abs(mean_residual - best.mean_residual) <=
                 kResidualTieEpsilon &&
             mean_contrast > best.mean_contrast)) {
          best.matched = true;
          best.blob_indices = std::move(matched);
          best.mean_residual = mean_residual;
          best.mean_contrast = mean_contrast;
        }
      }
    }
  }

  return best;
}

CirclesGridDetectionResult MakeFailure(int cols, int rows, std::string reason) {
  CirclesGridDetectionResult res{};
  res.found = false;
  res.cols = cols;
  res.rows = rows;
  res.reason = std::move(reason);
  return res;
}

}  // namespace

bool IsValidCirclesGridConfig(const CirclesGridConfig& config,
                              std::string* error) {
  if (config.cols < kMinCirclesGridCols || config.cols > kMaxCirclesGridCols) {
    if (error != nullptr) {
      *error = "cols out of valid range [3, 15]";
    }
    return false;
  }
  if (config.rows < kMinCirclesGridRows || config.rows > kMaxCirclesGridRows) {
    if (error != nullptr) {
      *error = "rows out of valid range [3, 20]";
    }
    return false;
  }
  if (!std::isfinite(config.spacing_m) ||
      config.spacing_m < kMinCirclesGridSpacingM ||
      config.spacing_m > kMaxCirclesGridSpacingM) {
    if (error != nullptr) {
      *error = "spacing_m must be finite and within [0.005, 1.0] m";
    }
    return false;
  }
  return true;
}

std::array<double, 2> AsymmetricCirclesGridObjectPointM(
    int col, int row, double spacing_m) noexcept {
  const double obj_x_m =
      static_cast<double>(2 * col + (row % 2)) * spacing_m;
  const double obj_y_m = static_cast<double>(row) * spacing_m;
  return {obj_x_m, obj_y_m};
}

CirclesGridDetectionResult DetectAsymmetricCirclesGrid(
    std::span<const uint8_t> gray_pixels, uint32_t width_px,
    uint32_t height_px, int cols, int rows, double spacing_m,
    uint32_t stride_bytes) {
  CirclesGridConfig config{};
  config.cols = cols;
  config.rows = rows;
  config.spacing_m = spacing_m;
  return DetectAsymmetricCirclesGrid(gray_pixels, width_px, height_px, config,
                                     stride_bytes);
}

CirclesGridDetectionResult DetectAsymmetricCirclesGrid(
    std::span<const uint8_t> gray_pixels, uint32_t width_px,
    uint32_t height_px, const CirclesGridConfig& config,
    uint32_t stride_bytes) {
  std::string config_error;
  if (!IsValidCirclesGridConfig(config, &config_error)) {
    return MakeFailure(config.cols, config.rows, std::move(config_error));
  }
  if (width_px < kMinImageDimPx || height_px < kMinImageDimPx ||
      width_px > kMaxImageDimPx || height_px > kMaxImageDimPx) {
    return MakeFailure(config.cols, config.rows,
                       "image dimensions out of supported range [32, 16384]");
  }

  const uint32_t effective_stride_bytes =
      stride_bytes == 0 ? width_px : stride_bytes;
  if (effective_stride_bytes < width_px) {
    return MakeFailure(config.cols, config.rows,
                       "stride_bytes is smaller than width_px");
  }
  const uint64_t required_bytes =
      static_cast<uint64_t>(height_px - 1) * effective_stride_bytes + width_px;
  if (gray_pixels.size() < required_bytes) {
    return MakeFailure(config.cols, config.rows,
                       "gray_pixels buffer smaller than required image size");
  }

  const size_t expected_count =
      static_cast<size_t>(config.cols) * static_cast<size_t>(config.rows);
  const int min_dim_px = static_cast<int>(std::min(width_px, height_px));
  const int max_blob_area_px = static_cast<int>(
      kMaxBlobAreaScaleFactor * static_cast<double>(width_px) *
      static_cast<double>(height_px) /
      static_cast<double>(
          std::max(kMinMaxAreaDivisor, config.cols * config.rows)));

  const int r_med_px = std::clamp(min_dim_px / kMedWindowDivisor,
                                  kMinMedWindowRadiusPx, kMaxMedWindowRadiusPx);
  const int r_small_px =
      std::clamp(min_dim_px / kSmallWindowDivisor, kMinSmallWindowRadiusPx,
                 kMaxSmallWindowRadiusPx);
  const int r_large_px =
      std::clamp(min_dim_px / kLargeWindowDivisor, kMinLargeWindowRadiusPx,
                 kMaxLargeWindowRadiusPx);

  const std::array<AdaptivePassConfig, 4> passes = {{
      {r_med_px, kPrimaryContrastFraction, kPrimaryMinContrastDeltaLuma,
       kMinBlobContrastPrimaryLuma},
      {r_small_px, kPrimaryContrastFraction, kPrimaryMinContrastDeltaLuma,
       kMinBlobContrastPrimaryLuma},
      {r_large_px, kPrimaryContrastFraction, kPrimaryMinContrastDeltaLuma,
       kMinBlobContrastPrimaryLuma},
      {r_med_px, kLowContrastFraction, kLowContrastMinContrastDeltaLuma,
       kMinBlobContrastLowLuma},
  }};

  const std::vector<uint64_t> integral = ComputeIntegralImage(
      gray_pixels, width_px, height_px, effective_stride_bytes);
  std::vector<int32_t> labels;
  std::vector<int32_t> bfs_queue;
  bfs_queue.reserve(kInitialBfsQueueReserve);

  bool saw_oversized_grid = false;
  bool saw_enough_blobs = false;

  for (const AdaptivePassConfig& pass : passes) {
    const std::vector<Blob> blobs = ExtractBlobsForPass(
        gray_pixels, width_px, height_px, effective_stride_bytes, integral,
        pass, max_blob_area_px, labels, bfs_queue);
    if (blobs.size() < expected_count) {
      continue;
    }
    saw_enough_blobs = true;

    const std::vector<SeedBasis> seeds = FindSeedBases(blobs);
    const size_t max_seeds = std::min(kMaxSeedsToTry, seeds.size());
    const size_t max_grow_nodes = expected_count + kMaxExtraLatticeBlobs;

    for (size_t s = 0; s < max_seeds; ++s) {
      const LatticeMap grown =
          GrowLatticeFromSeed(blobs, seeds[s], max_grow_nodes);
      if (grown.size() < expected_count) {
        continue;
      }

      const GridMatchCandidate match =
          ExtractCanonicalGrid(blobs, grown, config.cols, config.rows);
      if (match.oversized_grid_detected) {
        saw_oversized_grid = true;
      }
      if (!match.matched) {
        continue;
      }

      CirclesGridDetectionResult result{};
      result.found = true;
      result.cols = config.cols;
      result.rows = config.rows;
      result.points.reserve(expected_count);
      for (int r = 0; r < config.rows; ++r) {
        for (int c = 0; c < config.cols; ++c) {
          const int blob_idx =
              match.blob_indices[static_cast<size_t>(r * config.cols + c)];
          const Blob& b = blobs[static_cast<size_t>(blob_idx)];
          const std::array<double, 2> obj =
              AsymmetricCirclesGridObjectPointM(c, r, config.spacing_m);
          result.points.push_back(
              {obj[0], obj[1], b.u_px, b.v_px});
        }
      }
      return result;
    }
  }

  if (saw_oversized_grid) {
    return MakeFailure(config.cols, config.rows,
                       "detected circles grid exceeds requested dimensions");
  }
  if (!saw_enough_blobs) {
    return MakeFailure(config.cols, config.rows,
                       "insufficient circular blobs detected for target grid");
  }
  return MakeFailure(config.cols, config.rows,
                     "no valid complete asymmetric circles grid found");
}

}  // namespace vision
