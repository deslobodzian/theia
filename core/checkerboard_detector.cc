#include "core/checkerboard_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace vision {
namespace {

constexpr double kDegToRad = std::numbers::pi / 180.0;

// Image dimension bounds for fail-closed input validation.
constexpr uint32_t kMinImageDimPx = 32;
constexpr uint32_t kMaxImageDimPx = 16384;

// Pyramid downsampling configuration: 2x downsample for HD/large frames during
// initial saddle search, followed by full-resolution subpixel refinement.
constexpr uint32_t kDownsampleWidthThresholdPx = 960;
constexpr uint32_t kDownsampleFactor = 2;
constexpr float kBox2x2InvArea = 0.25f;
constexpr float kHessianCrossDiffScale = 0.25f;

// Multi-scale Gaussian-smoothed Hessian saddle detector parameters.
// Scales on the working image cover squares from ~10 px to >200 px full-res.
constexpr std::array<float, 3> kHalfResSaddleScalesPx = {1.2f, 2.4f, 4.5f};
constexpr std::array<float, 3> kFullResSaddleScalesPx = {1.5f, 2.8f, 5.0f};
constexpr float kGaussianTruncateSigma = 2.5f;
constexpr int kMinGaussianRadiusPx = 2;
constexpr int kMaxGaussianRadiusPx = 12;
constexpr float kHessianStepSigmaRatio = 0.7f;
// Minimum scale-normalized saddle strength sigma^2 * sqrt(-det(H)) on [0, 255].
// An ideal 255-contrast X-junction produces ~81; 4.5 allows low-contrast rooms.
constexpr float kMinSaddleResponse = 4.5f;
// Upper bound on tr(H)^2 / (-det(H)) = 4 * cot^2(crossing_angle).
// 20.0 accepts oblique crossing angles down to ~24 deg (heavy perspective tilt)
// while rejecting noisy step edges and dark/bright ridges.
constexpr float kMaxSaddleTraceSqRatio = 20.0f;
constexpr int kNmsRadiusPx = 3;
constexpr size_t kMaxRawSaddlePeaks = 2500;

// 2-fold circular checkerboard symmetry (cos(2*theta)/sin(2*theta)) filter.
constexpr int kRingSamples = 24;
constexpr std::array<double, 3> kRingRadiiPx = {4.0, 7.0, 11.0};
constexpr double kMinRingContrast = 14.0;
constexpr double kMinHarmonic2ContrastRatio = 0.20;
// Opposite-point asymmetry |I(theta) - I(theta+pi)| / contrast is ~0 for any
// (even oblique) X-junction and ~1.0 for L-corners/T-junctions; 0.55 tolerates
// strong illumination gradients/shadows while rejecting L- and T-junctions.
constexpr double kMaxAntiSymContrastRatio = 0.55;
constexpr double kMinCenterIntensityFrac = 0.12;
constexpr double kMaxCenterIntensityFrac = 0.88;
constexpr double kRingCenterOffsetPx = 1.0;
constexpr double kRingCenterSampleCount = 5.0;

// Full-resolution iterative gradient-orthogonality subpixel refinement.
constexpr int kSubpixMaxIters = 12;
constexpr double kSubpixConvergenceEpsPx = 1e-4;
constexpr int kSubpixMinWindowRadiusPx = 3;
constexpr int kSubpixMaxWindowRadiusPx = 8;
constexpr int kSubpixFinalMaxWindowRadiusPx = 7;
constexpr double kSubpixAdaptiveNeighborFrac = 0.28;
constexpr double kSubpixGaussianSigmaRatio = 0.5;
constexpr double kSubpixMinDetEps = 1e-6;
constexpr double kSubpixMinEigenRatio = 0.02;
constexpr double kSubpixMaxDriftRadiusRatio = 0.9;
constexpr double kSubpixMinDriftAllowancePx = 3.5;
constexpr double kSubpixFinalMaxDriftNeighborFrac = 0.25;
constexpr double kSobelNormScale = 0.125;

// Edge direction histogram and 4-sector alternating-quadrant validation.
constexpr int kEdgeHistBins = 36;
constexpr double kEdgeMinSampleRadiusPx = 1.5;
constexpr double kEdgeMinGradNorm = 1.0;
constexpr double kEdgeSuppressHalfWidthRad = 20.0 * kDegToRad;
constexpr double kMinEdgeSeparationRad = 20.0 * kDegToRad;
constexpr double kMinSecondEdgeStrengthRatio = 0.18;
constexpr double kSectorEdgeGuardFrac = 0.22;
constexpr double kSectorMaxGuardFrac = 0.40;
constexpr double kSectorMinGuardRad = 4.0 * kDegToRad;
constexpr std::array<double, 2> kSectorSampleRadiusFracs = {0.50, 0.85};
constexpr double kMinQuadrantSeparation = 12.0;
constexpr double kMinQuadrantSepRatio = 0.22;
constexpr double kMinCornerSeparationPx = 4.0;
constexpr size_t kMinMaxCandidatesFloor = 500;
constexpr size_t kCandidateMultiplierPerCorner = 6;

// Edge polarity and curved 2D lattice grower parameters.
constexpr double kMinSquareSizePx = 6.0;
constexpr double kSeedRayMaxAngleRad = 28.0 * kDegToRad;
constexpr double kNeighborEdgeAlignMaxAngleRad = 35.0 * kDegToRad;
constexpr double kEdgePolarityOffsetFrac = 0.11;
constexpr double kMinEdgePolarityOffsetPx = 2.0;
constexpr double kMaxEdgePolarityOffsetPx = 6.5;
constexpr double kMinEdgePolarityContrast = 8.0;
constexpr double kMinEdgePolarityContrastFrac = 0.16;
constexpr double kQuadPredTolFrac = 0.38;
constexpr double kGrowPredTolFrac = 0.38;
constexpr double kGrowMaxSideEnergy = 0.28;
constexpr double kMaxQuadAccelFrac = 0.50;
constexpr double kMinQuadAreaPx2 = 16.0;
constexpr double kMinGrowSearchRadiusPx = 4.0;
constexpr double kMaxGrowSearchRadiusPx = 80.0;
constexpr double kSeedAngleCostWeight = 2.0;
constexpr size_t kMaxSeedsToTry = 300;
constexpr int kMaxGridOvershootCells = 4;
constexpr int kMaxBorderTrimLayers = 2;
constexpr double kMinInteriorEnergyFloor = 0.02;
constexpr double kSpuriousBorderScoreRatio = 0.45;
constexpr double kSpuriousBorderEnergyRatio = 3.0;
constexpr double kCanonicalAxisTieEps = 1e-3;
constexpr double kGeometryEps = 1e-9;

struct GrayImageView {
  const uint8_t* data{nullptr};
  int width{0};
  int height{0};
  size_t stride{0};

  double SampleBilinear(double x, double y) const noexcept {
    if (!(x >= 0.0 && y >= 0.0 && x <= static_cast<double>(width - 1) &&
          y <= static_cast<double>(height - 1))) {
      return 0.0;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, width - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const double fx = x - static_cast<double>(x0);
    const double fy = y - static_cast<double>(y0);
    const uint8_t* r0 = data + static_cast<size_t>(y0) * stride;
    const uint8_t* r1 = data + static_cast<size_t>(y1) * stride;
    const double v00 = static_cast<double>(r0[x0]);
    const double v10 = static_cast<double>(r0[x1]);
    const double v01 = static_cast<double>(r1[x0]);
    const double v11 = static_cast<double>(r1[x1]);
    const double top = v00 + fx * (v10 - v00);
    const double bot = v01 + fx * (v11 - v01);
    return top + fy * (bot - top);
  }

  bool InBounds(double x, double y, double margin) const noexcept {
    return std::isfinite(x) && std::isfinite(y) && x >= margin &&
           y >= margin && x <= static_cast<double>(width - 1) - margin &&
           y <= static_cast<double>(height - 1) - margin;
  }
};

struct RawPeak {
  double x_px{0.0};
  double y_px{0.0};
  float response{0.0f};
  float scale_px{0.0f};
};

struct CornerCandidate {
  double x_px{0.0};
  double y_px{0.0};
  // Two local crossing line angles sorted in [0, pi): 0 <= alpha1 < alpha2 < pi.
  double alpha1_rad{0.0};
  double alpha2_rad{0.0};
  // True when Sector 0 (alpha1, alpha2) and Sector 2 (alpha1+pi, alpha2+pi) are
  // bright and Sectors 1, 3 are dark.
  bool sector0_is_bright{false};
  double contrast{0.0};
  double score{0.0};
  double ring_radius_px{0.0};
};

// Shortest undirected angular difference between two lines in [0, pi).
double LineAngleDiffRad(double a, double b) noexcept {
  double d = std::fmod(std::abs(a - b), std::numbers::pi);
  if (d > 0.5 * std::numbers::pi) d = std::numbers::pi - d;
  return d;
}

double WrapAnglePi(double a) noexcept {
  a = std::fmod(a, std::numbers::pi);
  if (a < 0.0) a += std::numbers::pi;
  return a;
}

double Cross2D(double ax, double ay, double bx, double by) noexcept {
  return ax * by - ay * bx;
}

// Separable 1D Gaussian blur of a float image.
void GaussianBlurSeparable(const std::vector<float>& src, int w, int h,
                           float sigma, std::vector<float>& tmp,
                           std::vector<float>& dst) {
  const int radius = std::clamp(
      static_cast<int>(std::ceil(kGaussianTruncateSigma * sigma)),
      kMinGaussianRadiusPx, kMaxGaussianRadiusPx);
  std::vector<float> kernel(static_cast<size_t>(2 * radius + 1), 0.0f);
  const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);
  float sum = 0.0f;
  for (int i = -radius; i <= radius; ++i) {
    const float v = std::exp(-static_cast<float>(i * i) * inv_2sigma2);
    kernel[static_cast<size_t>(i + radius)] = v;
    sum += v;
  }
  const float inv_sum = 1.0f / sum;
  for (float& v : kernel) v *= inv_sum;

  tmp.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
  dst.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

  // Horizontal pass.
  for (int y = 0; y < h; ++y) {
    const float* srow = src.data() + static_cast<size_t>(y) * w;
    float* trow = tmp.data() + static_cast<size_t>(y) * w;
    for (int x = 0; x < w; ++x) {
      float acc = 0.0f;
      if (x >= radius && x + radius < w) {
        for (int k = -radius; k <= radius; ++k) {
          acc += kernel[static_cast<size_t>(k + radius)] * srow[x + k];
        }
      } else {
        for (int k = -radius; k <= radius; ++k) {
          const int sx = std::clamp(x + k, 0, w - 1);
          acc += kernel[static_cast<size_t>(k + radius)] * srow[sx];
        }
      }
      trow[x] = acc;
    }
  }

  // Vertical pass.
  for (int y = 0; y < h; ++y) {
    float* drow = dst.data() + static_cast<size_t>(y) * w;
    std::fill(drow, drow + w, 0.0f);
    for (int k = -radius; k <= radius; ++k) {
      const int sy = std::clamp(y + k, 0, h - 1);
      const float kw = kernel[static_cast<size_t>(k + radius)];
      const float* trow = tmp.data() + static_cast<size_t>(sy) * w;
      for (int x = 0; x < w; ++x) {
        drow[x] += kw * trow[x];
      }
    }
  }
}

// Extracts multi-scale Hessian saddle local maxima on the working image (either
// 2x downsampled or full-res) and maps coordinates back to full resolution.
std::vector<RawPeak> ExtractSaddlePeaks(const GrayImageView& img) {
  const bool use_downsample = (img.width > static_cast<int>(kDownsampleWidthThresholdPx));
  const int ds = use_downsample ? static_cast<int>(kDownsampleFactor) : 1;
  const int ww = img.width / ds;
  const int wh = img.height / ds;

  std::vector<float> work(static_cast<size_t>(ww) * static_cast<size_t>(wh));
  if (use_downsample) {
    for (int y = 0; y < wh; ++y) {
      const uint8_t* r0 = img.data + static_cast<size_t>(2 * y) * img.stride;
      const uint8_t* r1 =
          img.data + static_cast<size_t>(2 * y + 1) * img.stride;
      float* dst = work.data() + static_cast<size_t>(y) * ww;
      for (int x = 0; x < ww; ++x) {
        const int sx = 2 * x;
        dst[x] = kBox2x2InvArea *
                 static_cast<float>(r0[sx] + r0[sx + 1] + r1[sx] + r1[sx + 1]);
      }
    }
  } else {
    for (int y = 0; y < wh; ++y) {
      const uint8_t* r0 = img.data + static_cast<size_t>(y) * img.stride;
      float* dst = work.data() + static_cast<size_t>(y) * ww;
      for (int x = 0; x < ww; ++x) {
        dst[x] = static_cast<float>(r0[x]);
      }
    }
  }

  const auto& scales =
      use_downsample ? kHalfResSaddleScalesPx : kFullResSaddleScalesPx;
  std::vector<float> best_resp(static_cast<size_t>(ww) * static_cast<size_t>(wh),
                               0.0f);
  std::vector<float> best_scale(
      static_cast<size_t>(ww) * static_cast<size_t>(wh), 0.0f);
  std::vector<float> tmp;
  std::vector<float> blurred;

  for (float sigma : scales) {
    GaussianBlurSeparable(work, ww, wh, sigma, tmp, blurred);
    const int d =
        std::max(1, static_cast<int>(std::lround(kHessianStepSigmaRatio * sigma)));
    const float inv_d2 = 1.0f / static_cast<float>(d * d);
    const float inv_4d2 = kHessianCrossDiffScale * inv_d2;
    const float scale_norm = sigma * sigma;

    if (ww <= 2 * d + 2 || wh <= 2 * d + 2) continue;

    for (int y = d + 1; y < wh - d - 1; ++y) {
      const float* row_m = blurred.data() + static_cast<size_t>(y - d) * ww;
      const float* row_c = blurred.data() + static_cast<size_t>(y) * ww;
      const float* row_p = blurred.data() + static_cast<size_t>(y + d) * ww;
      float* resp_row = best_resp.data() + static_cast<size_t>(y) * ww;
      float* scale_row = best_scale.data() + static_cast<size_t>(y) * ww;
      for (int x = d + 1; x < ww - d - 1; ++x) {
        const float lxx = (row_c[x - d] - 2.0f * row_c[x] + row_c[x + d]) * inv_d2;
        const float lyy = (row_m[x] - 2.0f * row_c[x] + row_p[x]) * inv_d2;
        const float lxy =
            (row_p[x + d] - row_p[x - d] - row_m[x + d] + row_m[x - d]) * inv_4d2;
        const float neg_det = lxy * lxy - lxx * lyy;
        if (!(neg_det > 0.0f)) continue;
        const float tr = lxx + lyy;
        if (tr * tr > kMaxSaddleTraceSqRatio * neg_det) continue;
        const float resp = scale_norm * std::sqrt(neg_det);
        if (resp > resp_row[x]) {
          resp_row[x] = resp;
          scale_row[x] = sigma * static_cast<float>(ds);
        }
      }
    }
  }

  // Non-maximum suppression over (2*kNmsRadiusPx + 1)^2 neighborhood.
  std::vector<RawPeak> peaks;
  const int border = kNmsRadiusPx + 1;
  for (int y = border; y < wh - border; ++y) {
    const float* rrow = best_resp.data() + static_cast<size_t>(y) * ww;
    const float* srow = best_scale.data() + static_cast<size_t>(y) * ww;
    for (int x = border; x < ww - border; ++x) {
      const float v = rrow[x];
      if (v < kMinSaddleResponse) continue;
      bool is_max = true;
      for (int dy = -kNmsRadiusPx; dy <= kNmsRadiusPx && is_max; ++dy) {
        const float* nrow = best_resp.data() + static_cast<size_t>(y + dy) * ww;
        for (int dx = -kNmsRadiusPx; dx <= kNmsRadiusPx; ++dx) {
          if (dx == 0 && dy == 0) continue;
          const float nv = nrow[x + dx];
          if (nv > v || (nv == v && (dy < 0 || (dy == 0 && dx < 0)))) {
            is_max = false;
            break;
          }
        }
      }
      if (!is_max) continue;

      // Exact box-downsample center mapping: 2x2 pixels [2x, 2x+1] center at 2x+0.5.
      const double full_x = use_downsample ? (2.0 * x + 0.5) : static_cast<double>(x);
      const double full_y = use_downsample ? (2.0 * y + 0.5) : static_cast<double>(y);
      peaks.push_back(RawPeak{full_x, full_y, v, srow[x]});
    }
  }

  if (peaks.size() > kMaxRawSaddlePeaks) {
    std::nth_element(
        peaks.begin(), peaks.begin() + static_cast<ptrdiff_t>(kMaxRawSaddlePeaks),
        peaks.end(), [](const RawPeak& a, const RawPeak& b) {
          return a.response > b.response;
        });
    peaks.resize(kMaxRawSaddlePeaks);
  }
  return peaks;
}

// Precomputed unit circle tables for the 2-fold circular symmetry ring.
struct RingTrigTable {
  std::array<double, kRingSamples> cos1{};
  std::array<double, kRingSamples> sin1{};
  std::array<double, kRingSamples> cos2{};
  std::array<double, kRingSamples> sin2{};

  RingTrigTable() {
    for (int k = 0; k < kRingSamples; ++k) {
      const double th =
          2.0 * std::numbers::pi * static_cast<double>(k) / kRingSamples;
      cos1[static_cast<size_t>(k)] = std::cos(th);
      sin1[static_cast<size_t>(k)] = std::sin(th);
      cos2[static_cast<size_t>(k)] = std::cos(2.0 * th);
      sin2[static_cast<size_t>(k)] = std::sin(2.0 * th);
    }
  }
};

const RingTrigTable& GetRingTrigTable() {
  static const RingTrigTable kTable;
  return kTable;
}

// Evaluates 2-fold circular checkerboard symmetry across multi-scale rings.
// Returns true if at least one ring passes symmetry and interior-center checks,
// writing the winning ring radius and symmetry score.
bool CheckCircularSymmetry(const GrayImageView& img, double cx, double cy,
                           double* out_best_radius_px,
                           double* out_best_score) noexcept {
  const auto& trig = GetRingTrigTable();
  constexpr int kHalfSamples = kRingSamples / 2;

  if (!img.InBounds(cx, cy, kRingCenterOffsetPx + 1.0)) return false;
  const double center_avg =
      (img.SampleBilinear(cx, cy) +
       img.SampleBilinear(cx - kRingCenterOffsetPx, cy) +
       img.SampleBilinear(cx + kRingCenterOffsetPx, cy) +
       img.SampleBilinear(cx, cy - kRingCenterOffsetPx) +
       img.SampleBilinear(cx, cy + kRingCenterOffsetPx)) /
      kRingCenterSampleCount;

  double best_score = 0.0;
  double best_radius = 0.0;
  for (double radius : kRingRadiiPx) {
    if (!img.InBounds(cx, cy, radius + 1.0)) continue;

    std::array<double, kRingSamples> p{};
    double a2 = 0.0;
    double b2 = 0.0;
    for (int k = 0; k < kRingSamples; ++k) {
      const size_t idx = static_cast<size_t>(k);
      const double v = img.SampleBilinear(cx + radius * trig.cos1[idx],
                                          cy + radius * trig.sin1[idx]);
      p[idx] = v;
      a2 += v * trig.cos2[idx];
      b2 += v * trig.sin2[idx];
    }
    const double inv_half_n = 2.0 / static_cast<double>(kRingSamples);
    const double m2 = std::hypot(a2 * inv_half_n, b2 * inv_half_n);

    // Symmetrized even profile q_k = 0.5 * (p(theta) + p(theta + pi)) cancels
    // linear illumination gradients identically while preserving full contrast
    // of arbitrary-angle (even oblique) X-junctions.
    double q_min = std::numeric_limits<double>::infinity();
    double q_max = -std::numeric_limits<double>::infinity();
    double anti_sym_sum = 0.0;
    for (int k = 0; k < kHalfSamples; ++k) {
      const double pa = p[static_cast<size_t>(k)];
      const double pb = p[static_cast<size_t>(k + kHalfSamples)];
      const double q = 0.5 * (pa + pb);
      q_min = std::min(q_min, q);
      q_max = std::max(q_max, q);
      anti_sym_sum += std::abs(pa - pb);
    }
    const double contrast = q_max - q_min;
    if (!(contrast >= kMinRingContrast)) continue;
    const double anti_sym_mean =
        anti_sym_sum / static_cast<double>(kHalfSamples);
    if (anti_sym_mean > kMaxAntiSymContrastRatio * contrast) continue;
    if (m2 < kMinHarmonic2ContrastRatio * contrast) continue;

    // Reject thin dark/bright ridges whose center sits at an intensity extremum.
    const double center_frac = (center_avg - q_min) / contrast;
    if (center_frac < kMinCenterIntensityFrac ||
        center_frac > kMaxCenterIntensityFrac) {
      continue;
    }

    const double score = m2 * (1.0 - anti_sym_mean / contrast);
    if (score > best_score) {
      best_score = score;
      best_radius = radius;
    }
  }

  if (!(best_score > 0.0)) return false;
  *out_best_radius_px = best_radius;
  *out_best_score = best_score;
  return true;
}

// Iterative gradient-orthogonality subpixel refinement (Forstner / cornerSubPix)
// using a symmetrically centered bilinear-sampled 3x3 Sobel window so there is
// zero integer-pixel-grid bias.
bool RefineCornerSubPix(const GrayImageView& img, double init_x, double init_y,
                        int window_radius_px, double max_drift_px,
                        double* out_x, double* out_y) noexcept {
  const int r = std::clamp(window_radius_px, kSubpixMinWindowRadiusPx,
                           kSubpixMaxWindowRadiusPx);
  const int patch_dim = 2 * r + 3;  // +1 border on each side for 3x3 Sobel
  const double margin = static_cast<double>(r + 2);
  if (!img.InBounds(init_x, init_y, margin)) return false;

  const double sigma_w = kSubpixGaussianSigmaRatio * static_cast<double>(r);
  const double inv_2sigma2 = 1.0 / (2.0 * sigma_w * sigma_w);

  // Stack-allocated patch buffer (max r = 8 -> patch_dim = 19 -> 361 doubles).
  constexpr int kMaxPatchDim = 2 * kSubpixMaxWindowRadiusPx + 3;
  std::array<double, kMaxPatchDim * kMaxPatchDim> patch{};
  std::array<double, (2 * kSubpixMaxWindowRadiusPx + 1)> weights_1d{};
  for (int i = -r; i <= r; ++i) {
    weights_1d[static_cast<size_t>(i + r)] =
        std::exp(-static_cast<double>(i * i) * inv_2sigma2);
  }

  double cx = init_x;
  double cy = init_y;
  for (int iter = 0; iter < kSubpixMaxIters; ++iter) {
    if (!img.InBounds(cx, cy, margin)) return false;

    for (int dy = -r - 1; dy <= r + 1; ++dy) {
      const double sy = cy + static_cast<double>(dy);
      const size_t row_off = static_cast<size_t>(dy + r + 1) * patch_dim;
      for (int dx = -r - 1; dx <= r + 1; ++dx) {
        patch[row_off + static_cast<size_t>(dx + r + 1)] =
            img.SampleBilinear(cx + static_cast<double>(dx), sy);
      }
    }

    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double bb1 = 0.0;
    double bb2 = 0.0;

    for (int dy = -r; dy <= r; ++dy) {
      const double wy = weights_1d[static_cast<size_t>(dy + r)];
      const size_t r_prev = static_cast<size_t>(dy + r) * patch_dim;
      const size_t r_curr = static_cast<size_t>(dy + r + 1) * patch_dim;
      const size_t r_next = static_cast<size_t>(dy + r + 2) * patch_dim;
      for (int dx = -r; dx <= r; ++dx) {
        const size_t col = static_cast<size_t>(dx + r + 1);
        const double gx =
            kSobelNormScale *
            ((patch[r_prev + col + 1] + 2.0 * patch[r_curr + col + 1] +
              patch[r_next + col + 1]) -
             (patch[r_prev + col - 1] + 2.0 * patch[r_curr + col - 1] +
              patch[r_next + col - 1]));
        const double gy =
            kSobelNormScale *
            ((patch[r_next + col - 1] + 2.0 * patch[r_next + col] +
              patch[r_next + col + 1]) -
             (patch[r_prev + col - 1] + 2.0 * patch[r_prev + col] +
              patch[r_prev + col + 1]));

        const double w = wy * weights_1d[static_cast<size_t>(dx + r)];
        const double gxx = w * gx * gx;
        const double gxy = w * gx * gy;
        const double gyy = w * gy * gy;
        a += gxx;
        b += gxy;
        c += gyy;
        bb1 += gxx * static_cast<double>(dx) + gxy * static_cast<double>(dy);
        bb2 += gxy * static_cast<double>(dx) + gyy * static_cast<double>(dy);
      }
    }

    const double det = a * c - b * b;
    const double tr = a + c;
    if (!(det > kSubpixMinDetEps) || !(tr > kSubpixMinDetEps)) return false;

    const double disc = std::sqrt(std::max(0.0, (a - c) * (a - c) + 4.0 * b * b));
    const double eig_max = 0.5 * (tr + disc);
    const double eig_min = 0.5 * (tr - disc);
    if (!(eig_max > 0.0) || eig_min < kSubpixMinEigenRatio * eig_max) {
      return false;
    }

    const double step_x = (c * bb1 - b * bb2) / det;
    const double step_y = (-b * bb1 + a * bb2) / det;
    if (!std::isfinite(step_x) || !std::isfinite(step_y)) return false;

    cx += step_x;
    cy += step_y;
    if (std::hypot(cx - init_x, cy - init_y) > max_drift_px) return false;
    if (std::hypot(step_x, step_y) < kSubpixConvergenceEpsPx) break;
  }

  if (!img.InBounds(cx, cy, 1.0)) return false;
  *out_x = cx;
  *out_y = cy;
  return true;
}

// Estimates the two crossing edge angles in [0, pi) and validates exact
// alternating-quadrant checkerboard contrast around a refined corner.
bool EstimateEdgesAndValidateQuadrants(const GrayImageView& img, double cx,
                                       double cy, double ring_radius_px,
                                       CornerCandidate* out) noexcept {
  const int r_edge = std::clamp(static_cast<int>(std::lround(ring_radius_px)),
                                kSubpixMinWindowRadiusPx,
                                kSubpixMaxWindowRadiusPx);
  const double margin = static_cast<double>(r_edge + 2);
  if (!img.InBounds(cx, cy, margin)) return false;

  std::array<double, kEdgeHistBins> hist{};
  hist.fill(0.0);
  const double r_max = static_cast<double>(r_edge);
  const double r_min_sq = kEdgeMinSampleRadiusPx * kEdgeMinSampleRadiusPx;
  const double r_max_sq = r_max * r_max;

  // Build circular orientation histogram of edge tangent angles in [0, pi).
  // Weight pixels by gradient magnitude AND radial alignment with lines
  // passing through (cx, cy) so unrelated neighboring edges are suppressed.
  for (int dy = -r_edge; dy <= r_edge; ++dy) {
    for (int dx = -r_edge; dx <= r_edge; ++dx) {
      const double dist_sq = static_cast<double>(dx * dx + dy * dy);
      if (dist_sq < r_min_sq || dist_sq > r_max_sq) continue;
      const double px = cx + static_cast<double>(dx);
      const double py = cy + static_cast<double>(dy);
      const double gx =
          0.5 * (img.SampleBilinear(px + 1.0, py) - img.SampleBilinear(px - 1.0, py));
      const double gy =
          0.5 * (img.SampleBilinear(px, py + 1.0) - img.SampleBilinear(px, py - 1.0));
      const double gnorm = std::hypot(gx, gy);
      if (gnorm < kEdgeMinGradNorm) continue;

      const double inv_dist = 1.0 / std::sqrt(dist_sq);
      const double cos_orth =
          std::abs(gx * static_cast<double>(dx) + gy * static_cast<double>(dy)) *
          inv_dist / gnorm;
      const double radial_weight = (1.0 - cos_orth) * (1.0 - cos_orth);
      if (radial_weight <= 0.0) continue;

      // Edge tangent is perpendicular to gradient: (-gy, gx).
      const double tangent_angle = WrapAnglePi(std::atan2(gx, -gy));
      const double bin_f =
          tangent_angle * static_cast<double>(kEdgeHistBins) / std::numbers::pi;
      const int b0 = static_cast<int>(std::floor(bin_f)) % kEdgeHistBins;
      const int b1 = (b0 + 1) % kEdgeHistBins;
      const double frac = bin_f - std::floor(bin_f);
      const double w = gnorm * radial_weight;
      hist[static_cast<size_t>(b0)] += w * (1.0 - frac);
      hist[static_cast<size_t>(b1)] += w * frac;
    }
  }

  // Smooth circularly with 5-tap binomial kernel [1, 4, 6, 4, 1] / 16.
  std::array<double, kEdgeHistBins> smooth{};
  for (int i = 0; i < kEdgeHistBins; ++i) {
    auto at = [&](int off) {
      return hist[static_cast<size_t>((i + off + kEdgeHistBins) % kEdgeHistBins)];
    };
    smooth[static_cast<size_t>(i)] =
        (at(-2) + 4.0 * at(-1) + 6.0 * at(0) + 4.0 * at(1) + at(2)) / 16.0;
  }

  // Find dominant edge peak 1.
  int p1 = 0;
  for (int i = 1; i < kEdgeHistBins; ++i) {
    if (smooth[static_cast<size_t>(i)] > smooth[static_cast<size_t>(p1)]) {
      p1 = i;
    }
  }
  const double v1 = smooth[static_cast<size_t>(p1)];
  if (!(v1 > 0.0)) return false;

  auto refine_bin = [&](int idx) -> double {
    const double ym = smooth[static_cast<size_t>((idx - 1 + kEdgeHistBins) % kEdgeHistBins)];
    const double y0 = smooth[static_cast<size_t>(idx)];
    const double yp = smooth[static_cast<size_t>((idx + 1) % kEdgeHistBins)];
    const double denom = ym - 2.0 * y0 + yp;
    double delta = 0.0;
    if (std::abs(denom) > kGeometryEps) {
      delta = std::clamp(0.5 * (ym - yp) / denom, -0.5, 0.5);
    }
    return WrapAnglePi((static_cast<double>(idx) + delta) * std::numbers::pi /
                       static_cast<double>(kEdgeHistBins));
  };

  const double angle1 = refine_bin(p1);

  // Find second distinct edge peak outside +/- kEdgeSuppressHalfWidthRad of peak 1.
  int p2 = -1;
  double v2 = 0.0;
  for (int i = 0; i < kEdgeHistBins; ++i) {
    const double bin_angle =
        static_cast<double>(i) * std::numbers::pi /
        static_cast<double>(kEdgeHistBins);
    if (LineAngleDiffRad(bin_angle, angle1) < kEdgeSuppressHalfWidthRad) {
      continue;
    }
    if (smooth[static_cast<size_t>(i)] > v2) {
      v2 = smooth[static_cast<size_t>(i)];
      p2 = i;
    }
  }
  if (p2 < 0 || v2 < kMinSecondEdgeStrengthRatio * v1) return false;
  const double angle2 = refine_bin(p2);
  if (LineAngleDiffRad(angle1, angle2) < kMinEdgeSeparationRad) return false;

  double a1 = angle1;
  double a2 = angle2;
  if (a1 > a2) std::swap(a1, a2);

  // Sample intensity inside the 4 exact angular sectors defined by a1 and a2.
  const std::array<double, 4> sec_start = {a1, a2, a1 + std::numbers::pi,
                                           a2 + std::numbers::pi};
  const std::array<double, 4> sec_end = {a2, a1 + std::numbers::pi,
                                         a2 + std::numbers::pi,
                                         a1 + 2.0 * std::numbers::pi};
  std::array<double, 4> sector_mean{};
  const std::array<double, 2> sample_radii = {
      kSectorSampleRadiusFracs[0] * ring_radius_px,
      kSectorSampleRadiusFracs[1] * ring_radius_px};
  for (int s = 0; s < 4; ++s) {
    const double span = sec_end[static_cast<size_t>(s)] -
                        sec_start[static_cast<size_t>(s)];
    const double guard =
        std::min(kSectorMaxGuardFrac * span,
                 std::max(kSectorMinGuardRad, kSectorEdgeGuardFrac * span));
    const double lo = sec_start[static_cast<size_t>(s)] + guard;
    const double hi = sec_end[static_cast<size_t>(s)] - guard;
    constexpr int kAnglesPerSector = 3;
    double sum = 0.0;
    int cnt = 0;
    for (int ai = 0; ai < kAnglesPerSector; ++ai) {
      const double frac =
          static_cast<double>(ai) / static_cast<double>(kAnglesPerSector - 1);
      const double th = lo + frac * (hi - lo);
      const double ct = std::cos(th);
      const double st = std::sin(th);
      for (double rad : sample_radii) {
        sum += img.SampleBilinear(cx + rad * ct, cy + rad * st);
        ++cnt;
      }
    }
    sector_mean[static_cast<size_t>(s)] = sum / static_cast<double>(cnt);
  }

  const double sep_02_bright =
      std::min(sector_mean[0], sector_mean[2]) -
      std::max(sector_mean[1], sector_mean[3]);
  const double sep_13_bright =
      std::min(sector_mean[1], sector_mean[3]) -
      std::max(sector_mean[0], sector_mean[2]);
  const double sep = std::max(sep_02_bright, sep_13_bright);
  const double s_min = *std::min_element(sector_mean.begin(), sector_mean.end());
  const double s_max = *std::max_element(sector_mean.begin(), sector_mean.end());
  const double dyn_range = s_max - s_min;
  if (!(sep >= kMinQuadrantSeparation) || !(dyn_range > kGeometryEps) ||
      sep < kMinQuadrantSepRatio * dyn_range) {
    return false;
  }

  out->x_px = cx;
  out->y_px = cy;
  out->alpha1_rad = a1;
  out->alpha2_rad = a2;
  out->sector0_is_bright = (sep_02_bright > sep_13_bright);
  out->contrast = sep;
  out->score = sep * std::sqrt(std::clamp(v2 / v1, 0.0, 1.0));
  out->ring_radius_px = ring_radius_px;
  return true;
}

// Returns expected cross-edge polarity sign (+1 or -1) of val(p + n) - val(p - n)
// where n = (-dy, dx) for a ray aligned with one of `c`'s two crossing lines,
// or 0 if `dir_angle` does not align within `max_angle_rad`.
int CornerEdgePolarity(const CornerCandidate& c, double dir_angle_rad,
                       double max_angle_rad) noexcept {
  const double d1 = LineAngleDiffRad(dir_angle_rad, c.alpha1_rad);
  const double d2 = LineAngleDiffRad(dir_angle_rad, c.alpha2_rad);
  if (std::min(d1, d2) > max_angle_rad) return 0;
  // Moving slightly in +n = (-dy, dx) increases atan2(y, x).
  // Across alpha1 (in either +alpha1 or -alpha1 direction), +n enters Sector 0/2.
  // Across alpha2 (in either +alpha2 or -alpha2 direction), +n enters Sector 1/3.
  if (d1 <= d2) {
    return c.sector0_is_bright ? +1 : -1;
  }
  return c.sector0_is_bright ? -1 : +1;
}

// Measures cross-edge intensity polarity sign along segment A -> B using normal
// n = (-dy, dx). Returns +1 (pos side bright), -1 (neg side bright), or 0 if
// contrast is insufficient or flips sign along the segment (e.g. skipped corner).
int MeasureSegmentPolarity(const GrayImageView& img, const CornerCandidate& a,
                           const CornerCandidate& b) noexcept {
  const double vx = b.x_px - a.x_px;
  const double vy = b.y_px - a.y_px;
  const double len = std::hypot(vx, vy);
  if (!(len >= kMinSquareSizePx)) return 0;

  const double nx = -vy / len;
  const double ny = vx / len;
  const double delta = std::clamp(kEdgePolarityOffsetFrac * len,
                                  kMinEdgePolarityOffsetPx,
                                  kMaxEdgePolarityOffsetPx);
  const double min_contrast =
      std::max(kMinEdgePolarityContrast,
               kMinEdgePolarityContrastFrac * std::min(a.contrast, b.contrast));

  constexpr std::array<double, 3> kSampleTs = {0.25, 0.50, 0.75};
  int sign = 0;
  for (double t : kSampleTs) {
    const double mx = a.x_px + t * vx;
    const double my = a.y_px + t * vy;
    const double px = mx + delta * nx;
    const double py = my + delta * ny;
    const double qx = mx - delta * nx;
    const double qy = my - delta * ny;
    if (!img.InBounds(px, py, 1.0) || !img.InBounds(qx, qy, 1.0)) return 0;
    const double diff = img.SampleBilinear(px, py) - img.SampleBilinear(qx, qy);
    if (std::abs(diff) < min_contrast) return 0;
    const int s = (diff > 0.0) ? +1 : -1;
    if (sign == 0) {
      sign = s;
    } else if (sign != s) {
      return 0;
    }
  }
  return sign;
}

// Validates that A -> B is a genuine single-square checkerboard edge connecting
// compatible corners with consistent alternating polarity.
bool IsValidCheckerboardEdge(const GrayImageView& img, const CornerCandidate& a,
                             const CornerCandidate& b,
                             double align_tol_rad) noexcept {
  const double vx = b.x_px - a.x_px;
  const double vy = b.y_px - a.y_px;
  if (!(std::hypot(vx, vy) >= kMinSquareSizePx)) return false;

  const double dir_angle = WrapAnglePi(std::atan2(vy, vx));
  const int pol_a = CornerEdgePolarity(a, dir_angle, align_tol_rad);
  if (pol_a == 0) return false;
  const int pol_b = CornerEdgePolarity(b, dir_angle, align_tol_rad);
  if (pol_b != -pol_a) return false;

  const int seg_pol = MeasureSegmentPolarity(img, a, b);
  return seg_pol == pol_a;
}

// Checks whether quad (p00, p01, p11, p10) is strictly convex with positive
// orientation in image coordinates (+X right, +Y down) and non-degenerate area.
bool IsConvexPositiveQuad(const CornerCandidate& p00,
                          const CornerCandidate& p01,
                          const CornerCandidate& p11,
                          const CornerCandidate& p10) noexcept {
  const std::array<std::array<double, 2>, 4> pts = {{
      {p00.x_px, p00.y_px},
      {p01.x_px, p01.y_px},
      {p11.x_px, p11.y_px},
      {p10.x_px, p10.y_px},
  }};
  double area2 = 0.0;
  for (int i = 0; i < 4; ++i) {
    const auto& prev = pts[static_cast<size_t>(i)];
    const auto& cur = pts[static_cast<size_t>((i + 1) % 4)];
    const auto& next = pts[static_cast<size_t>((i + 2) % 4)];
    const double e1x = cur[0] - prev[0];
    const double e1y = cur[1] - prev[1];
    const double e2x = next[0] - cur[0];
    const double e2y = next[1] - cur[1];
    if (!(Cross2D(e1x, e1y, e2x, e2y) > kGeometryEps)) return false;
    area2 += Cross2D(prev[0], prev[1], cur[0], cur[1]);
  }
  return 0.5 * area2 >= kMinQuadAreaPx2;
}

bool SegmentsProperlyIntersect(double ax, double ay, double bx, double by,
                               double cx, double cy, double dx,
                               double dy) noexcept {
  const double d1 = Cross2D(dx - cx, dy - cy, ax - cx, ay - cy);
  const double d2 = Cross2D(dx - cx, dy - cy, bx - cx, by - cy);
  const double d3 = Cross2D(bx - ax, by - ay, cx - ax, cy - ay);
  const double d4 = Cross2D(bx - ax, by - ay, dx - ax, dy - ay);
  if (((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) &&
      ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))) {
    return true;
  }
  return false;
}

struct Grid2D {
  int rows{0};
  int cols{0};
  // Candidate indices in row-major order (r * cols + c).
  std::vector<int> idx;

  int At(int r, int c) const noexcept {
    return idx[static_cast<size_t>(r * cols + c)];
  }
  int& At(int r, int c) noexcept {
    return idx[static_cast<size_t>(r * cols + c)];
  }
};

// Finds the closest valid checkerboard neighbor along unit ray (dx, dy) from
// candidate `seed_idx`.
int FindRayNeighbor(const GrayImageView& img,
                    const std::vector<CornerCandidate>& cands, int seed_idx,
                    double dx, double dy) noexcept {
  const auto& seed = cands[static_cast<size_t>(seed_idx)];
  const double cos_thresh = std::cos(kSeedRayMaxAngleRad);
  int best_idx = -1;
  double best_cost = std::numeric_limits<double>::infinity();

  for (size_t i = 0; i < cands.size(); ++i) {
    if (static_cast<int>(i) == seed_idx) continue;
    const auto& c = cands[i];
    const double vx = c.x_px - seed.x_px;
    const double vy = c.y_px - seed.y_px;
    const double dist = std::hypot(vx, vy);
    if (!(dist >= kMinSquareSizePx)) continue;
    const double cos_ang = (vx * dx + vy * dy) / dist;
    if (cos_ang < cos_thresh) continue;
    const double cost = dist * (1.0 + kSeedAngleCostWeight * (1.0 - cos_ang));
    if (cost >= best_cost) continue;
    if (!IsValidCheckerboardEdge(img, seed, c, kNeighborEdgeAlignMaxAngleRad)) {
      continue;
    }
    best_cost = cost;
    best_idx = static_cast<int>(i);
  }
  return best_idx;
}

// Initializes a valid right-handed 2x2 seed quad anchored at `seed_idx`.
bool BuildSeedQuad(const GrayImageView& img,
                   const std::vector<CornerCandidate>& cands, int seed_idx,
                   Grid2D* out_grid) {
  const auto& s = cands[static_cast<size_t>(seed_idx)];
  const std::array<std::array<double, 2>, 4> rays = {{
      {std::cos(s.alpha1_rad), std::sin(s.alpha1_rad)},
      {-std::cos(s.alpha1_rad), -std::sin(s.alpha1_rad)},
      {std::cos(s.alpha2_rad), std::sin(s.alpha2_rad)},
      {-std::cos(s.alpha2_rad), -std::sin(s.alpha2_rad)},
  }};
  std::array<int, 4> nbr = {-1, -1, -1, -1};
  for (int k = 0; k < 4; ++k) {
    nbr[static_cast<size_t>(k)] = FindRayNeighbor(
        img, cands, seed_idx, rays[static_cast<size_t>(k)][0],
        rays[static_cast<size_t>(k)][1]);
  }

  // Try all 4 quadrant pairs (axis1 +/- with axis2 +/-).
  constexpr std::array<std::pair<int, int>, 4> kQuadPairs = {
      {{0, 2}, {0, 3}, {1, 2}, {1, 3}}};
  double best_err = std::numeric_limits<double>::infinity();
  Grid2D best_grid;

  for (const auto& [k1, k2] : kQuadPairs) {
    int n1 = nbr[static_cast<size_t>(k1)];
    int n2 = nbr[static_cast<size_t>(k2)];
    if (n1 < 0 || n2 < 0 || n1 == n2) continue;

    // Order so (seed -> n1) x (seed -> n2) > 0 (right-handed in image space).
    const double v1x = cands[static_cast<size_t>(n1)].x_px - s.x_px;
    const double v1y = cands[static_cast<size_t>(n1)].y_px - s.y_px;
    const double v2x = cands[static_cast<size_t>(n2)].x_px - s.x_px;
    const double v2y = cands[static_cast<size_t>(n2)].y_px - s.y_px;
    if (Cross2D(v1x, v1y, v2x, v2y) < 0.0) {
      std::swap(n1, n2);
    }

    const auto& c1 = cands[static_cast<size_t>(n1)];
    const auto& c2 = cands[static_cast<size_t>(n2)];
    const double pred_x = c1.x_px + c2.x_px - s.x_px;
    const double pred_y = c1.y_px + c2.y_px - s.y_px;
    const double step_scale = std::max(std::hypot(c1.x_px - s.x_px, c1.y_px - s.y_px),
                                       std::hypot(c2.x_px - s.x_px, c2.y_px - s.y_px));
    const double max_err =
        std::clamp(kQuadPredTolFrac * step_scale, kMinGrowSearchRadiusPx,
                   kMaxGrowSearchRadiusPx);

    int best_diag = -1;
    double best_diag_dist = max_err;
    for (size_t i = 0; i < cands.size(); ++i) {
      const int ii = static_cast<int>(i);
      if (ii == seed_idx || ii == n1 || ii == n2) continue;
      const double d = std::hypot(cands[i].x_px - pred_x, cands[i].y_px - pred_y);
      if (d >= best_diag_dist) continue;
      if (!IsConvexPositiveQuad(s, c1, cands[i], c2)) continue;
      if (!IsValidCheckerboardEdge(img, c1, cands[i],
                                   kNeighborEdgeAlignMaxAngleRad) ||
          !IsValidCheckerboardEdge(img, c2, cands[i],
                                   kNeighborEdgeAlignMaxAngleRad)) {
        continue;
      }
      best_diag_dist = d;
      best_diag = ii;
    }

    if (best_diag >= 0) {
      const double norm_err = best_diag_dist / std::max(step_scale, 1.0);
      if (norm_err < best_err) {
        best_err = norm_err;
        best_grid.rows = 2;
        best_grid.cols = 2;
        best_grid.idx = {seed_idx, n1, n2, best_diag};
      }
    }
  }

  if (best_grid.idx.size() != 4) return false;
  *out_grid = std::move(best_grid);
  return true;
}

// Extrapolates the next corner position along a 1D chain ending at p_prev,
// p_curr (with optional p_prev2 for quadratic curvature/foreshortening tracking).
std::array<double, 2> PredictNextCorner(
    const CornerCandidate& p_curr, const CornerCandidate& p_prev,
    const CornerCandidate* p_prev2) noexcept {
  const double v1x = p_curr.x_px - p_prev.x_px;
  const double v1y = p_curr.y_px - p_prev.y_px;
  if (!p_prev2) {
    return {p_curr.x_px + v1x, p_curr.y_px + v1y};
  }
  const double v0x = p_prev.x_px - p_prev2->x_px;
  const double v0y = p_prev.y_px - p_prev2->y_px;
  double ax = v1x - v0x;
  double ay = v1y - v0y;
  const double v1_len = std::hypot(v1x, v1y);
  const double a_len = std::hypot(ax, ay);
  const double max_a = kMaxQuadAccelFrac * v1_len;
  if (a_len > max_a && a_len > kGeometryEps) {
    const double s = max_a / a_len;
    ax *= s;
    ay *= s;
  }
  return {p_curr.x_px + v1x + ax, p_curr.y_px + v1y + ay};
}

enum class GrowSide : int {
  kRight = 0,
  kLeft = 1,
  kBottom = 2,
  kTop = 3,
};

struct ProposedSide {
  bool valid{false};
  GrowSide side{GrowSide::kRight};
  std::vector<int> new_indices;
  double energy{std::numeric_limits<double>::infinity()};
};

ProposedSide ProposeSideGrowth(const GrayImageView& img,
                               const std::vector<CornerCandidate>& cands,
                               const Grid2D& grid,
                               const std::vector<uint8_t>& used_in_grid,
                               GrowSide side) {
  ProposedSide prop;
  prop.side = side;

  const bool horizontal_grow =
      (side == GrowSide::kRight || side == GrowSide::kLeft);
  const int line_len = horizontal_grow ? grid.rows : grid.cols;
  const int depth = horizontal_grow ? grid.cols : grid.rows;
  prop.new_indices.assign(static_cast<size_t>(line_len), -1);

  std::vector<uint8_t> used_temp = used_in_grid;
  double energy_sum = 0.0;

  for (int i = 0; i < line_len; ++i) {
    int idx_curr = -1;
    int idx_prev = -1;
    int idx_prev2 = -1;
    if (side == GrowSide::kRight) {
      idx_curr = grid.At(i, grid.cols - 1);
      idx_prev = grid.At(i, grid.cols - 2);
      if (depth >= 3) idx_prev2 = grid.At(i, grid.cols - 3);
    } else if (side == GrowSide::kLeft) {
      idx_curr = grid.At(i, 0);
      idx_prev = grid.At(i, 1);
      if (depth >= 3) idx_prev2 = grid.At(i, 2);
    } else if (side == GrowSide::kBottom) {
      idx_curr = grid.At(grid.rows - 1, i);
      idx_prev = grid.At(grid.rows - 2, i);
      if (depth >= 3) idx_prev2 = grid.At(grid.rows - 3, i);
    } else {
      idx_curr = grid.At(0, i);
      idx_prev = grid.At(1, i);
      if (depth >= 3) idx_prev2 = grid.At(2, i);
    }

    const auto& p_curr = cands[static_cast<size_t>(idx_curr)];
    const auto& p_prev = cands[static_cast<size_t>(idx_prev)];
    const CornerCandidate* p_prev2 =
        (idx_prev2 >= 0) ? &cands[static_cast<size_t>(idx_prev2)] : nullptr;

    const auto pred = PredictNextCorner(p_curr, p_prev, p_prev2);
    const double step_len =
        std::hypot(p_curr.x_px - p_prev.x_px, p_curr.y_px - p_prev.y_px);
    const double search_r =
        std::clamp(kGrowPredTolFrac * step_len, kMinGrowSearchRadiusPx,
                   kMaxGrowSearchRadiusPx);

    int best_cand = -1;
    double best_dist = search_r;
    for (size_t k = 0; k < cands.size(); ++k) {
      if (used_temp[k]) continue;
      const double d =
          std::hypot(cands[k].x_px - pred[0], cands[k].y_px - pred[1]);
      if (d >= best_dist) continue;

      if (!IsValidCheckerboardEdge(img, p_curr, cands[k],
                                   kNeighborEdgeAlignMaxAngleRad)) {
        continue;
      }

      if (i > 0) {
        const int adj_new_idx = prop.new_indices[static_cast<size_t>(i - 1)];
        const int adj_curr_idx =
            (side == GrowSide::kRight)
                ? grid.At(i - 1, grid.cols - 1)
                : ((side == GrowSide::kLeft)
                       ? grid.At(i - 1, 0)
                       : ((side == GrowSide::kBottom)
                              ? grid.At(grid.rows - 1, i - 1)
                              : grid.At(0, i - 1)));
        const auto& adj_new = cands[static_cast<size_t>(adj_new_idx)];
        const auto& adj_curr = cands[static_cast<size_t>(adj_curr_idx)];
        if (!IsValidCheckerboardEdge(img, adj_new, cands[k],
                                     kNeighborEdgeAlignMaxAngleRad)) {
          continue;
        }
        bool quad_ok = false;
        if (side == GrowSide::kRight) {
          quad_ok = IsConvexPositiveQuad(adj_curr, adj_new, cands[k], p_curr);
        } else if (side == GrowSide::kLeft) {
          quad_ok = IsConvexPositiveQuad(adj_new, adj_curr, p_curr, cands[k]);
        } else if (side == GrowSide::kBottom) {
          quad_ok = IsConvexPositiveQuad(adj_curr, p_curr, cands[k], adj_new);
        } else {
          quad_ok = IsConvexPositiveQuad(adj_new, cands[k], p_curr, adj_curr);
        }
        if (!quad_ok) continue;
      }

      best_dist = d;
      best_cand = static_cast<int>(k);
    }

    if (best_cand < 0) {
      return prop;  // Side incomplete; cannot expand along this side.
    }
    prop.new_indices[static_cast<size_t>(i)] = best_cand;
    used_temp[static_cast<size_t>(best_cand)] = 1;
    energy_sum += best_dist / std::max(step_len, 1.0);
  }

  prop.energy = energy_sum / static_cast<double>(line_len);
  prop.valid = (prop.energy <= kGrowMaxSideEnergy);
  return prop;
}

void ApplySideGrowth(Grid2D& grid, const ProposedSide& prop,
                     std::vector<uint8_t>& used_in_grid) {
  for (int idx : prop.new_indices) {
    used_in_grid[static_cast<size_t>(idx)] = 1;
  }

  Grid2D next;
  if (prop.side == GrowSide::kRight) {
    next.rows = grid.rows;
    next.cols = grid.cols + 1;
    next.idx.resize(static_cast<size_t>(next.rows * next.cols));
    for (int r = 0; r < grid.rows; ++r) {
      for (int c = 0; c < grid.cols; ++c) next.At(r, c) = grid.At(r, c);
      next.At(r, grid.cols) = prop.new_indices[static_cast<size_t>(r)];
    }
  } else if (prop.side == GrowSide::kLeft) {
    next.rows = grid.rows;
    next.cols = grid.cols + 1;
    next.idx.resize(static_cast<size_t>(next.rows * next.cols));
    for (int r = 0; r < grid.rows; ++r) {
      next.At(r, 0) = prop.new_indices[static_cast<size_t>(r)];
      for (int c = 0; c < grid.cols; ++c) next.At(r, c + 1) = grid.At(r, c);
    }
  } else if (prop.side == GrowSide::kBottom) {
    next.rows = grid.rows + 1;
    next.cols = grid.cols;
    next.idx.resize(static_cast<size_t>(next.rows * next.cols));
    for (int r = 0; r < grid.rows; ++r) {
      for (int c = 0; c < grid.cols; ++c) next.At(r, c) = grid.At(r, c);
    }
    for (int c = 0; c < grid.cols; ++c) {
      next.At(grid.rows, c) = prop.new_indices[static_cast<size_t>(c)];
    }
  } else {
    next.rows = grid.rows + 1;
    next.cols = grid.cols;
    next.idx.resize(static_cast<size_t>(next.rows * next.cols));
    for (int c = 0; c < grid.cols; ++c) {
      next.At(0, c) = prop.new_indices[static_cast<size_t>(c)];
    }
    for (int r = 0; r < grid.rows; ++r) {
      for (int c = 0; c < grid.cols; ++c) next.At(r + 1, c) = grid.At(r, c);
    }
  }
  grid = std::move(next);
}

// Validates topological non-self-intersection, strict quad convexity, and
// global 2-coloring checkerboard edge parity across the entire grid.
bool ValidateGridTopologyAndParity(const GrayImageView& img,
                                   const std::vector<CornerCandidate>& cands,
                                   const Grid2D& grid) {
  if (grid.rows < kMinCheckerboardDim || grid.cols < kMinCheckerboardDim) {
    return false;
  }

  // Verify every quad is strictly convex and positively oriented.
  for (int r = 0; r < grid.rows - 1; ++r) {
    for (int c = 0; c < grid.cols - 1; ++c) {
      if (!IsConvexPositiveQuad(cands[static_cast<size_t>(grid.At(r, c))],
                                cands[static_cast<size_t>(grid.At(r, c + 1))],
                                cands[static_cast<size_t>(grid.At(r + 1, c + 1))],
                                cands[static_cast<size_t>(grid.At(r + 1, c))])) {
        return false;
      }
    }
  }

  // Verify global alternating checkerboard parity on 100% of internal edges.
  // For a right-handed grid, horizontal edge (r, c)->(r, c+1) has +n pointing
  // toward +row; vertical edge (r, c)->(r+1, c) has +n pointing toward -col.
  // Hence on a valid checkerboard coloring, both horizontal and vertical edge
  // polarities strictly alternate with (r + c) % 2 AND are mutually opposite
  // at every (r, c) (since square (r, c)-(r+1, c+1) lies on +n of the top edge
  // and on -n of the left edge!).
  int base_h_parity = 0;
  for (int r = 0; r < grid.rows; ++r) {
    for (int c = 0; c < grid.cols - 1; ++c) {
      const int pol = MeasureSegmentPolarity(
          img, cands[static_cast<size_t>(grid.At(r, c))],
          cands[static_cast<size_t>(grid.At(r, c + 1))]);
      if (pol == 0) return false;
      const int norm_pol = (((r + c) & 1) == 0) ? pol : -pol;
      if (base_h_parity == 0) {
        base_h_parity = norm_pol;
      } else if (norm_pol != base_h_parity) {
        return false;
      }
    }
  }
  for (int r = 0; r < grid.rows - 1; ++r) {
    for (int c = 0; c < grid.cols; ++c) {
      const int pol = MeasureSegmentPolarity(
          img, cands[static_cast<size_t>(grid.At(r, c))],
          cands[static_cast<size_t>(grid.At(r + 1, c))]);
      if (pol == 0) return false;
      const int norm_pol = (((r + c) & 1) == 0) ? pol : -pol;
      if (norm_pol != -base_h_parity) return false;
    }
  }

  // Verify no two non-adjacent grid edges intersect.
  struct EdgeSeg {
    int u{0};
    int v{0};
  };
  std::vector<EdgeSeg> edges;
  edges.reserve(static_cast<size_t>(grid.rows * (grid.cols - 1) +
                                    (grid.rows - 1) * grid.cols));
  for (int r = 0; r < grid.rows; ++r) {
    for (int c = 0; c < grid.cols - 1; ++c) {
      edges.push_back({grid.At(r, c), grid.At(r, c + 1)});
    }
  }
  for (int r = 0; r < grid.rows - 1; ++r) {
    for (int c = 0; c < grid.cols; ++c) {
      edges.push_back({grid.At(r, c), grid.At(r + 1, c)});
    }
  }
  for (size_t i = 0; i < edges.size(); ++i) {
    const auto& ea = edges[i];
    const auto& pa0 = cands[static_cast<size_t>(ea.u)];
    const auto& pa1 = cands[static_cast<size_t>(ea.v)];
    for (size_t j = i + 1; j < edges.size(); ++j) {
      const auto& eb = edges[j];
      if (ea.u == eb.u || ea.u == eb.v || ea.v == eb.u || ea.v == eb.v) {
        continue;
      }
      const auto& pb0 = cands[static_cast<size_t>(eb.u)];
      const auto& pb1 = cands[static_cast<size_t>(eb.v)];
      if (SegmentsProperlyIntersect(pa0.x_px, pa0.y_px, pa1.x_px, pa1.y_px,
                                    pb0.x_px, pb0.y_px, pb1.x_px, pb1.y_px)) {
        return false;
      }
    }
  }
  return true;
}

double MeanGridScore(const std::vector<CornerCandidate>& cands,
                     const Grid2D& grid) noexcept {
  double sum = 0.0;
  for (int idx : grid.idx) sum += cands[static_cast<size_t>(idx)].score;
  return grid.idx.empty() ? 0.0 : sum / static_cast<double>(grid.idx.size());
}

// Computes normalized second-difference smoothness energy for a specific row or
// column against its adjacent interior layers.
double ComputeBorderLayerEnergy(const std::vector<CornerCandidate>& cands,
                                const Grid2D& grid, bool is_row,
                                int layer_idx) noexcept {
  double sum = 0.0;
  int cnt = 0;
  if (is_row && grid.rows >= 3) {
    const int r1 = (layer_idx == 0) ? 1 : (grid.rows - 2);
    const int r2 = (layer_idx == 0) ? 2 : (grid.rows - 3);
    for (int c = 0; c < grid.cols; ++c) {
      const auto& p0 = cands[static_cast<size_t>(grid.At(layer_idx, c))];
      const auto& p1 = cands[static_cast<size_t>(grid.At(r1, c))];
      const auto& p2 = cands[static_cast<size_t>(grid.At(r2, c))];
      const double pred_x = 2.0 * p1.x_px - p2.x_px;
      const double pred_y = 2.0 * p1.y_px - p2.y_px;
      const double step = std::max(1.0, std::hypot(p1.x_px - p2.x_px, p1.y_px - p2.y_px));
      sum += std::hypot(p0.x_px - pred_x, p0.y_px - pred_y) / step;
      ++cnt;
    }
  } else if (!is_row && grid.cols >= 3) {
    const int c1 = (layer_idx == 0) ? 1 : (grid.cols - 2);
    const int c2 = (layer_idx == 0) ? 2 : (grid.cols - 3);
    for (int r = 0; r < grid.rows; ++r) {
      const auto& p0 = cands[static_cast<size_t>(grid.At(r, layer_idx))];
      const auto& p1 = cands[static_cast<size_t>(grid.At(r, c1))];
      const auto& p2 = cands[static_cast<size_t>(grid.At(r, c2))];
      const double pred_x = 2.0 * p1.x_px - p2.x_px;
      const double pred_y = 2.0 * p1.y_px - p2.y_px;
      const double step = std::max(1.0, std::hypot(p1.x_px - p2.x_px, p1.y_px - p2.y_px));
      sum += std::hypot(p0.x_px - pred_x, p0.y_px - pred_y) / step;
      ++cnt;
    }
  }
  return cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
}

double ComputeInteriorEnergy(const std::vector<CornerCandidate>& cands,
                             const Grid2D& grid) noexcept {
  double sum = 0.0;
  int cnt = 0;
  for (int r = 0; r < grid.rows; ++r) {
    for (int c = 1; c < grid.cols - 1; ++c) {
      const auto& pm = cands[static_cast<size_t>(grid.At(r, c - 1))];
      const auto& pc = cands[static_cast<size_t>(grid.At(r, c))];
      const auto& pp = cands[static_cast<size_t>(grid.At(r, c + 1))];
      const double mid_x = 0.5 * (pm.x_px + pp.x_px);
      const double mid_y = 0.5 * (pm.y_px + pp.y_px);
      const double step =
          std::max(1.0, 0.5 * std::hypot(pp.x_px - pm.x_px, pp.y_px - pm.y_px));
      sum += std::hypot(pc.x_px - mid_x, pc.y_px - mid_y) / step;
      ++cnt;
    }
  }
  return cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
}

// Trims ONLY demonstrably spurious border rows/cols (weak contrast or large
// structural distortion relative to interior). Genuine larger wrong-dimension
// checkerboards have uniform strong borders and are intentionally NOT trimmed,
// so dimension mismatch fails closed.
bool TryTrimSpuriousBordersToTarget(const std::vector<CornerCandidate>& cands,
                                    Grid2D& grid, int target_rows,
                                    int target_cols) {
  if (grid.rows == target_rows && grid.cols == target_cols) return true;
  if (grid.rows < target_rows || grid.cols < target_cols) return false;
  if ((grid.rows - target_rows) + (grid.cols - target_cols) >
      kMaxBorderTrimLayers) {
    return false;
  }

  auto trim_row = [](const Grid2D& g, bool drop_top) {
    Grid2D out;
    out.rows = g.rows - 1;
    out.cols = g.cols;
    out.idx.resize(static_cast<size_t>(out.rows * out.cols));
    const int r_off = drop_top ? 1 : 0;
    for (int r = 0; r < out.rows; ++r) {
      for (int c = 0; c < out.cols; ++c) out.At(r, c) = g.At(r + r_off, c);
    }
    return out;
  };
  auto trim_col = [](const Grid2D& g, bool drop_left) {
    Grid2D out;
    out.rows = g.rows;
    out.cols = g.cols - 1;
    out.idx.resize(static_cast<size_t>(out.rows * out.cols));
    const int c_off = drop_left ? 1 : 0;
    for (int r = 0; r < out.rows; ++r) {
      for (int c = 0; c < out.cols; ++c) out.At(r, c) = g.At(r, c + c_off);
    }
    return out;
  };

  while (grid.rows > target_rows || grid.cols > target_cols) {
    const double mean_score = MeanGridScore(cands, grid);
    const double int_energy =
        std::max(kMinInteriorEnergyFloor, ComputeInteriorEnergy(cands, grid));
    bool trimmed = false;

    if (grid.rows > target_rows) {
      double top_score = 0.0;
      double bot_score = 0.0;
      for (int c = 0; c < grid.cols; ++c) {
        top_score += cands[static_cast<size_t>(grid.At(0, c))].score;
        bot_score += cands[static_cast<size_t>(grid.At(grid.rows - 1, c))].score;
      }
      top_score /= static_cast<double>(grid.cols);
      bot_score /= static_cast<double>(grid.cols);
      const double top_energy = ComputeBorderLayerEnergy(cands, grid, true, 0);
      const double bot_energy =
          ComputeBorderLayerEnergy(cands, grid, true, grid.rows - 1);
      const bool top_spurious =
          (top_score < kSpuriousBorderScoreRatio * mean_score) ||
          (top_energy > kSpuriousBorderEnergyRatio * int_energy);
      const bool bot_spurious =
          (bot_score < kSpuriousBorderScoreRatio * mean_score) ||
          (bot_energy > kSpuriousBorderEnergyRatio * int_energy);
      if (top_spurious || bot_spurious) {
        const bool drop_top =
            top_spurious && (!bot_spurious || top_score < bot_score);
        grid = trim_row(grid, drop_top);
        trimmed = true;
      }
    }

    if (!trimmed && grid.cols > target_cols) {
      double left_score = 0.0;
      double right_score = 0.0;
      for (int r = 0; r < grid.rows; ++r) {
        left_score += cands[static_cast<size_t>(grid.At(r, 0))].score;
        right_score += cands[static_cast<size_t>(grid.At(r, grid.cols - 1))].score;
      }
      left_score /= static_cast<double>(grid.rows);
      right_score /= static_cast<double>(grid.rows);
      const double left_energy = ComputeBorderLayerEnergy(cands, grid, false, 0);
      const double right_energy =
          ComputeBorderLayerEnergy(cands, grid, false, grid.cols - 1);
      const bool left_spurious =
          (left_score < kSpuriousBorderScoreRatio * mean_score) ||
          (left_energy > kSpuriousBorderEnergyRatio * int_energy);
      const bool right_spurious =
          (right_score < kSpuriousBorderScoreRatio * mean_score) ||
          (right_energy > kSpuriousBorderEnergyRatio * int_energy);
      if (left_spurious || right_spurious) {
        const bool drop_left =
            left_spurious && (!right_spurious || left_score < right_score);
        grid = trim_col(grid, drop_left);
        trimmed = true;
      }
    }

    if (!trimmed) return false;
  }
  return grid.rows == target_rows && grid.cols == target_cols;
}

// Canonicalizes an (expected_rows x expected_cols) corner matrix into right-
// handed image-space row-major order (+col roughly +X, +row roughly +Y, with
// positive 2D cross product).
std::vector<std::array<double, 2>> CanonicalizeGridCorners(
    std::vector<std::array<double, 2>> pts, int rows, int cols) {
  auto at = [&](const std::vector<std::array<double, 2>>& v, int r,
                int c) -> const std::array<double, 2>& {
    return v[static_cast<size_t>(r * cols + c)];
  };

  auto mean_axes = [&](const std::vector<std::array<double, 2>>& v,
                       double& ucx, double& ucy, double& urx, double& ury) {
    ucx = ucy = urx = ury = 0.0;
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols - 1; ++c) {
        const auto& p0 = at(v, r, c);
        const auto& p1 = at(v, r, c + 1);
        ucx += p1[0] - p0[0];
        ucy += p1[1] - p0[1];
      }
    }
    for (int r = 0; r < rows - 1; ++r) {
      for (int c = 0; c < cols; ++c) {
        const auto& p0 = at(v, r, c);
        const auto& p1 = at(v, r + 1, c);
        urx += p1[0] - p0[0];
        ury += p1[1] - p0[1];
      }
    }
    const double nc = std::max(kGeometryEps, std::hypot(ucx, ucy));
    const double nr = std::max(kGeometryEps, std::hypot(urx, ury));
    ucx /= nc;
    ucy /= nc;
    urx /= nr;
    ury /= nr;
  };

  // Ensure right-handedness (+col x +row > 0 in image coordinates).
  double ucx = 0.0, ucy = 0.0, urx = 0.0, ury = 0.0;
  mean_axes(pts, ucx, ucy, urx, ury);
  if (Cross2D(ucx, ucy, urx, ury) < 0.0) {
    std::vector<std::array<double, 2>> flipped(pts.size());
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        flipped[static_cast<size_t>(r * cols + c)] = at(pts, rows - 1 - r, c);
      }
    }
    pts = std::move(flipped);
  }

  // Generate all shape-preserving right-handed rotations (2 if rows != cols,
  // 4 if rows == cols) and pick the canonical orientation (+col ~ +X, +row ~ +Y,
  // deterministic tie-break near +/- 90 deg).
  std::vector<std::vector<std::array<double, 2>>> variants;
  variants.push_back(pts);

  // 180-degree rotation always preserves (rows, cols) and right-handedness.
  {
    std::vector<std::array<double, 2>> rot180(pts.size());
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        rot180[static_cast<size_t>(r * cols + c)] =
            at(pts, rows - 1 - r, cols - 1 - c);
      }
    }
    variants.push_back(std::move(rot180));
  }

  if (rows == cols) {
    std::vector<std::array<double, 2>> rot90(pts.size());
    std::vector<std::array<double, 2>> rot270(pts.size());
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        // 90 deg CW: new(r, c) = old(rows - 1 - c, r) -> preserves right-handedness.
        rot90[static_cast<size_t>(r * cols + c)] = at(pts, rows - 1 - c, r);
        // 90 deg CCW: new(r, c) = old(c, cols - 1 - r) -> preserves right-handedness.
        rot270[static_cast<size_t>(r * cols + c)] = at(pts, c, cols - 1 - r);
      }
    }
    variants.push_back(std::move(rot90));
    variants.push_back(std::move(rot270));
  }

  size_t best_idx = 0;
  double best_primary = -std::numeric_limits<double>::infinity();
  double best_secondary = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < variants.size(); ++i) {
    mean_axes(variants[i], ucx, ucy, urx, ury);
    const double primary = ucx + ury;
    const double secondary = ucy - urx;
    if (primary > best_primary + kCanonicalAxisTieEps ||
        (std::abs(primary - best_primary) <= kCanonicalAxisTieEps &&
         secondary > best_secondary)) {
      best_primary = primary;
      best_secondary = secondary;
      best_idx = i;
    }
  }
  return variants[best_idx];
}

}  // namespace

CheckerboardDetectionResult DetectCheckerboard(
    std::span<const uint8_t> gray_pixels, uint32_t width, uint32_t height,
    int expected_cols, int expected_rows, uint32_t stride_bytes) {
  CheckerboardDetectionResult result;
  if (expected_cols < kMinCheckerboardDim ||
      expected_cols > kMaxCheckerboardDim ||
      expected_rows < kMinCheckerboardDim ||
      expected_rows > kMaxCheckerboardDim) {
    result.reason = "invalid checkerboard inner-corner dimensions";
    return result;
  }
  if (width < kMinImageDimPx || height < kMinImageDimPx ||
      width > kMaxImageDimPx || height > kMaxImageDimPx) {
    result.reason = "image dimensions out of valid range";
    return result;
  }
  const uint32_t effective_stride = (stride_bytes == 0) ? width : stride_bytes;
  if (effective_stride < width) {
    result.reason = "image stride is smaller than width";
    return result;
  }
  if (gray_pixels.empty() || gray_pixels.size() < static_cast<size_t>(width) ||
      (height > 1u &&
       (gray_pixels.size() - static_cast<size_t>(width)) /
               static_cast<size_t>(effective_stride) <
           static_cast<size_t>(height - 1u))) {
    result.reason = "gray pixel buffer is smaller than width/height/stride";
    return result;
  }

  const GrayImageView img{gray_pixels.data(), static_cast<int>(width),
                          static_cast<int>(height),
                          static_cast<size_t>(effective_stride)};

  // Stage 1-2: Multi-scale Hessian saddle peaks on optional 2x pyramid.
  const std::vector<RawPeak> raw_peaks = ExtractSaddlePeaks(img);
  if (raw_peaks.size() <
      static_cast<size_t>(expected_cols * expected_rows)) {
    result.reason = "too few checkerboard saddle candidates detected";
    return result;
  }

  // Stage 3: 2-fold circular symmetry filter + full-res subpixel refinement +
  // local edge directions & 4-sector alternating-quadrant validation.
  std::vector<CornerCandidate> refined;
  refined.reserve(raw_peaks.size());
  for (const auto& pk : raw_peaks) {
    double best_ring_r = 0.0;
    double ring_score = 0.0;
    if (!CheckCircularSymmetry(img, pk.x_px, pk.y_px, &best_ring_r,
                               &ring_score)) {
      continue;
    }

    const int subpix_r = std::clamp(
        static_cast<int>(std::lround(best_ring_r)), kSubpixMinWindowRadiusPx,
        kSubpixMaxWindowRadiusPx);
    const double max_drift = std::max(
        kSubpixMinDriftAllowancePx,
        kSubpixMaxDriftRadiusRatio * static_cast<double>(subpix_r));
    double rx = 0.0;
    double ry = 0.0;
    if (!RefineCornerSubPix(img, pk.x_px, pk.y_px, subpix_r, max_drift, &rx,
                            &ry)) {
      continue;
    }

    CornerCandidate cand;
    if (!EstimateEdgesAndValidateQuadrants(img, rx, ry, best_ring_r, &cand)) {
      continue;
    }
    refined.push_back(cand);
  }

  // Sort by descending corner score and deduplicate converged corners.
  std::sort(refined.begin(), refined.end(),
            [](const CornerCandidate& a, const CornerCandidate& b) {
              return a.score > b.score;
            });

  const size_t max_cands =
      std::max(kMinMaxCandidatesFloor,
               static_cast<size_t>(expected_cols * expected_rows) *
                   kCandidateMultiplierPerCorner);
  const double min_sep_sq = kMinCornerSeparationPx * kMinCornerSeparationPx;
  std::vector<CornerCandidate> cands;
  cands.reserve(std::min(refined.size(), max_cands));
  for (const auto& rc : refined) {
    bool dup = false;
    for (const auto& kept : cands) {
      const double dx = rc.x_px - kept.x_px;
      const double dy = rc.y_px - kept.y_px;
      if (dx * dx + dy * dy < min_sep_sq) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      cands.push_back(rc);
      if (cands.size() >= max_cands) break;
    }
  }

  const size_t expected_total =
      static_cast<size_t>(expected_cols * expected_rows);
  if (cands.size() < expected_total) {
    result.reason = "insufficient validated checkerboard corners detected";
    return result;
  }

  // Stage 4: Grow 2D lattices from top seed corners using curved extrapolation.
  const int max_grow_dim =
      std::max(expected_cols, expected_rows) + kMaxGridOvershootCells;
  std::vector<uint8_t> claimed_by_large_grid(cands.size(), 0);

  bool found_match = false;
  Grid2D matched_grid;
  bool matched_transposed = false;
  double matched_score = -1.0;

  int largest_grown_rows = 0;
  int largest_grown_cols = 0;

  const size_t seeds_to_try = std::min(cands.size(), kMaxSeedsToTry);
  for (size_t seed_i = 0; seed_i < seeds_to_try; ++seed_i) {
    if (claimed_by_large_grid[seed_i]) continue;

    Grid2D grid;
    if (!BuildSeedQuad(img, cands, static_cast<int>(seed_i), &grid)) continue;

    std::vector<uint8_t> used_in_grid(cands.size(), 0);
    for (int idx : grid.idx) used_in_grid[static_cast<size_t>(idx)] = 1;

    while (true) {
      ProposedSide best_prop;
      constexpr std::array<GrowSide, 4> kSides = {
          GrowSide::kRight, GrowSide::kLeft, GrowSide::kBottom, GrowSide::kTop};
      for (GrowSide side : kSides) {
        const bool horiz = (side == GrowSide::kRight || side == GrowSide::kLeft);
        if (horiz && grid.cols >= max_grow_dim) continue;
        if (!horiz && grid.rows >= max_grow_dim) continue;
        ProposedSide p = ProposeSideGrowth(img, cands, grid, used_in_grid, side);
        if (p.valid && p.energy < best_prop.energy) {
          best_prop = std::move(p);
        }
      }
      if (!best_prop.valid) break;
      ApplySideGrowth(grid, best_prop, used_in_grid);
    }

    if (grid.rows >= kMinCheckerboardDim && grid.cols >= kMinCheckerboardDim) {
      const size_t grown_total =
          static_cast<size_t>(grid.rows) * static_cast<size_t>(grid.cols);
      if (grown_total >= expected_total) {
        for (int idx : grid.idx) {
          claimed_by_large_grid[static_cast<size_t>(idx)] = 1;
        }
      }
      if (grid.rows * grid.cols > largest_grown_rows * largest_grown_cols) {
        largest_grown_rows = grid.rows;
        largest_grown_cols = grid.cols;
      }
    }

    // Check direct (expected_rows x expected_cols) or transposed match,
    // trimming only demonstrably spurious border attachments.
    Grid2D direct_cand = grid;
    bool direct_ok = TryTrimSpuriousBordersToTarget(
        cands, direct_cand, expected_rows, expected_cols);
    if (direct_ok && ValidateGridTopologyAndParity(img, cands, direct_cand)) {
      const double sc = MeanGridScore(cands, direct_cand);
      if (sc > matched_score) {
        matched_score = sc;
        matched_grid = std::move(direct_cand);
        matched_transposed = false;
        found_match = true;
      }
      break;
    }

    if (expected_cols != expected_rows) {
      Grid2D trans_cand = grid;
      bool trans_ok = TryTrimSpuriousBordersToTarget(
          cands, trans_cand, expected_cols, expected_rows);
      if (trans_ok && ValidateGridTopologyAndParity(img, cands, trans_cand)) {
        const double sc = MeanGridScore(cands, trans_cand);
        if (sc > matched_score) {
          matched_score = sc;
          matched_grid = std::move(trans_cand);
          matched_transposed = true;
          found_match = true;
        }
        break;
      }
    }
  }

  if (!found_match) {
    if (largest_grown_rows > 0 && largest_grown_cols > 0) {
      result.reason = "detected checkerboard dimensions (" +
                      std::to_string(largest_grown_cols) + "x" +
                      std::to_string(largest_grown_rows) +
                      ") do not match expected (" +
                      std::to_string(expected_cols) + "x" +
                      std::to_string(expected_rows) + ")";
    } else {
      result.reason = "no complete checkerboard lattice detected";
    }
    return result;
  }

  // Transpose if matched as (expected_cols x expected_rows).
  Grid2D oriented;
  oriented.rows = expected_rows;
  oriented.cols = expected_cols;
  oriented.idx.resize(expected_total);
  if (!matched_transposed) {
    oriented = std::move(matched_grid);
  } else {
    for (int r = 0; r < expected_rows; ++r) {
      for (int c = 0; c < expected_cols; ++c) {
        oriented.At(r, c) = matched_grid.At(c, r);
      }
    }
  }

  // Stage 5: Final full-resolution adaptive cornerSubPix polish using each
  // corner's exact nearest grid-neighbor distance.
  std::vector<std::array<double, 2>> polished(expected_total);
  for (int r = 0; r < expected_rows; ++r) {
    for (int c = 0; c < expected_cols; ++c) {
      const auto& cur = cands[static_cast<size_t>(oriented.At(r, c))];
      double d_nn = std::numeric_limits<double>::infinity();
      constexpr std::array<std::pair<int, int>, 4> kDirs = {
          {{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
      for (const auto& [dr, dc] : kDirs) {
        const int nr = r + dr;
        const int nc = c + dc;
        if (nr < 0 || nr >= expected_rows || nc < 0 || nc >= expected_cols) {
          continue;
        }
        const auto& nb = cands[static_cast<size_t>(oriented.At(nr, nc))];
        d_nn = std::min(d_nn, std::hypot(nb.x_px - cur.x_px, nb.y_px - cur.y_px));
      }
      if (!std::isfinite(d_nn) || !(d_nn >= kMinSquareSizePx)) {
        result.reason = "degenerate corner spacing in matched checkerboard";
        return result;
      }

      const int final_r = std::clamp(
          static_cast<int>(std::lround(kSubpixAdaptiveNeighborFrac * d_nn)),
          kSubpixMinWindowRadiusPx, kSubpixFinalMaxWindowRadiusPx);
      const double max_drift = kSubpixFinalMaxDriftNeighborFrac * d_nn;
      double fx = cur.x_px;
      double fy = cur.y_px;
      if (RefineCornerSubPix(img, cur.x_px, cur.y_px, final_r, max_drift, &fx,
                             &fy)) {
        polished[static_cast<size_t>(r * expected_cols + c)] = {fx, fy};
      } else {
        polished[static_cast<size_t>(r * expected_cols + c)] = {cur.x_px,
                                                                cur.y_px};
      }
      const auto& pt = polished[static_cast<size_t>(r * expected_cols + c)];
      if (!img.InBounds(pt[0], pt[1], 1.0)) {
        result.reason = "refined checkerboard corner lies outside image bounds";
        return result;
      }
    }
  }

  // Stage 6: Canonicalize ordering to right-handed image-space row-major.
  result.corners_px =
      CanonicalizeGridCorners(std::move(polished), expected_rows, expected_cols);
  result.cols = expected_cols;
  result.rows = expected_rows;
  result.found = true;
  result.reason = "ok";
  return result;
}

}  // namespace vision
