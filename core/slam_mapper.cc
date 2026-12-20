#include "core/slam_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "core/pose_history.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

// Fallback pinhole horizontal FOV (~65 deg) when uncalibrated in local mode.
constexpr double kFallbackCameraHfovDeg = 65.0;
// Nominal lens height (m) used only for 2D obstacle Z-slice gating in
// local_camera mode when no camera extrinsics provide a floor Z=0 reference.
constexpr double kLocalCameraNominalHeightM = 0.50;
// Pixel-center offset (px) mapping discrete integer grid indices to ray centers.
constexpr double kPixelCenterOffsetPx = 0.5;
// Neighborhood half-width (depth-grid pixels) for median AprilTag depth lookup.
constexpr int kTagDepthSampleRadiusPx = 2;
// Scale calibration thresholds, EMA smoothing, and hold windows.
constexpr double kMinAnchorDepthValue = 1e-5;
constexpr double kMinMultiTagDepthSpread = 0.02;
constexpr double kMinJointTagFloorDepthSpread = 0.02;
constexpr double kMinFloorAffineDepthSpread = 0.04;
constexpr double kMaxJointFitFloorMedianErrM = 0.25;
constexpr double kMinJointFitValidBinFraction = 0.60;
constexpr double kMinScaleSlope = 1e-5;
constexpr double kMaxScaleSlope = 1e5;
constexpr double kMinValidInverseDepthDenom = 1e-4;
constexpr double kScaleEmaAlpha = 0.35;
constexpr double kAprilTagSingleTagConfidence = 0.85;
constexpr double kAprilTagFloorBonusConfidence = 0.05;
constexpr double kAprilTagPerExtraTagConfidence = 0.05;
constexpr double kFloorPlaneScaleConfidence = 0.65;
constexpr double kFallbackRelativeConfidence = 0.25;
constexpr int64_t kAprilTagAnchorHoldNs = 10LL * kNsPerS;

// Floor-plane calibration ray geometry bounds (lower 25% of active camera ROI).
constexpr double kFloorScanStartYFraction = 0.75;
constexpr double kMinFloorCameraHeightM = 0.08;
constexpr double kMinFloorRayDownZ = 0.05;
constexpr double kFloorAnchorMinRangeM = 0.50;
constexpr double kFloorAnchorMaxRangeM = 4.50;
constexpr size_t kMinFloorAnchorSamples = 6u;
constexpr size_t kFloorBinCount = 8u;
constexpr size_t kMinSamplesPerFloorBin = 2u;
constexpr double kFloorTrimLowQuantile = 0.30;
constexpr double kFloorTrimHighQuantile = 0.70;

// Un-letterboxing ROI validation, flying-pixel edge filter, and 3D voxel bounds.
constexpr double kMinValidRoiSpan = 1e-4;
constexpr double kRoiBoundsEps = 1e-5;
constexpr double kDepthEdgeGradDenomEps = 1e-4;
constexpr double kSkyLowDisparityMargin = 0.04;
constexpr double kSkyUpwardRayMinZ = 0.05;
constexpr double kMinVoxelZM = -0.05;
constexpr double kMaxVoxelZMarginM = 0.45;
constexpr double kFieldVoxelBoundsMarginM = 0.50;

// Occupancy grid log-odds parameters and safety caps.
constexpr uint32_t kMaxGridCellsPerAxis = 2048u;
constexpr float kLogOddsHit = 0.85f;
constexpr float kLogOddsMiss = -0.35f;
constexpr float kLogOddsMin = -3.5f;
constexpr float kLogOddsMax = 3.5f;
// Corresponds to occupancy probability >= ~0.657 (wire byte >= 168).
constexpr float kLogOddsOccupiedThreshold = 0.65f;
constexpr float kLogOddsUnknownDecayEps = 0.02f;
constexpr float kDecayNoopThreshold = 0.9999f;
constexpr int kOccupancyWireProbSpanInt = 254;
constexpr double kOccupancyWireProbSpan = 254.0;
constexpr uint8_t kCellMarkNone = 0u;
constexpr uint8_t kCellMarkFree = 1u;
constexpr uint8_t kCellMarkHit = 2u;

// 3D voxel running weight bounds, pruning threshold, and height-tint ramp.
// Cap above kMaxSlamMinVoxelHits (20) so multi-hit thresholds stay reachable
// under exponential decay.
constexpr float kMaxVoxelWeight = 40.0f;
constexpr float kFullConfidenceVoxelWeight = 5.0f;
constexpr float kMinVoxelWeightToKeep = 0.15f;
// Small grace window under exponential decay so N consecutive hits at 10-120 Hz
// pass min_voxel_hits = N while strictly rejecting (N-1)-hit transients.
constexpr float kVoxelHitDecayGraceWeight = 0.05f;
constexpr float kMaxColorByteFloat = 255.0f;
constexpr uint8_t kNeutralGrayByte = 128u;
constexpr double kMinHeightTintSpanM = 0.25;
constexpr double kHeightTintRedBase = 70.0;
constexpr double kHeightTintRedRange = 140.0;
constexpr double kHeightTintGreenBase = 120.0;
constexpr double kHeightTintGreenRange = 80.0;
constexpr double kHeightTintBlueBase = 200.0;
constexpr double kHeightTintBlueRange = 130.0;
constexpr size_t kInitialFloorSamplesReserve = 64u;

// Binary wire / Base64 / pixel-packing constants.
constexpr unsigned kBitsPerByte = 8u;
constexpr uint32_t kByteMask = 0xFFu;
constexpr size_t kBase64InputBlockBytes = 3u;
constexpr size_t kBase64OutputBlockChars = 4u;
constexpr unsigned kBase64SextetBits = 6u;
constexpr uint32_t kBase64SextetMask = 0x3Fu;
constexpr size_t kRgbBytesPerPixel = 3u;
constexpr size_t kBgraBytesPerPixel = 4u;
constexpr int kMaxRgbByte = 255;
// Upper magnitude bound on quantized voxel indices (well within int32_t).
constexpr double kMaxVoxelIndexMagnitude = 1e8;

constexpr double kMinDepthNormalizationSpan = 1e-5;
constexpr double kMinFallbackRangeGapM = 0.10;

struct ProjectedSlamPoint {
  float x_m;
  float y_m;
  float z_m;
  uint8_t r;
  uint8_t g;
  uint8_t b;
};

struct FloorAnchorSample {
  double d{0.0};
  double y{0.0};
  double z_floor_m{0.0};
};

void ResolveValidDepthRoi(const DepthMapResult& depth, double* roi_x,
                          double* roi_y, double* roi_w,
                          double* roi_h) noexcept {
  *roi_x = 0.0;
  *roi_y = 0.0;
  *roi_w = 1.0;
  *roi_h = 1.0;
  if (std::isfinite(depth.valid_roi_x) && std::isfinite(depth.valid_roi_y) &&
      std::isfinite(depth.valid_roi_w) && std::isfinite(depth.valid_roi_h) &&
      depth.valid_roi_x >= 0.0 && depth.valid_roi_y >= 0.0 &&
      depth.valid_roi_w > kMinValidRoiSpan &&
      depth.valid_roi_h > kMinValidRoiSpan &&
      depth.valid_roi_x + depth.valid_roi_w <= 1.0 + kRoiBoundsEps &&
      depth.valid_roi_y + depth.valid_roi_h <= 1.0 + kRoiBoundsEps) {
    *roi_x = depth.valid_roi_x;
    *roi_y = depth.valid_roi_y;
    *roi_w = std::min(depth.valid_roi_w, 1.0 - *roi_x);
    *roi_h = std::min(depth.valid_roi_h, 1.0 - *roi_y);
  }
}

// Detects silhouette / flying-pixel depth discontinuities across 4-connected
// neighbors inside the active ROI bounds.
bool IsDepthDiscontinuity(const std::vector<float>& vals, uint32_t w,
                          uint32_t gx_min, uint32_t gx_max, uint32_t gy_min,
                          uint32_t gy_max, uint32_t gx, uint32_t gy,
                          float raw_d, double max_rel_grad) noexcept {
  if (max_rel_grad <= 0.0) return false;
  const double d_abs = static_cast<double>(raw_d);
  const double denom = std::max(std::abs(d_abs), kDepthEdgeGradDenomEps);
  double max_jump = 0.0;
  auto check = [&](uint32_t nx, uint32_t ny) {
    const float nv = vals[static_cast<size_t>(ny) * w + nx];
    if (std::isfinite(nv)) {
      max_jump = std::max(max_jump, std::abs(static_cast<double>(nv) - d_abs));
    }
  };
  if (gx > gx_min) check(gx - 1u, gy);
  if (gx + 1u < gx_max) check(gx + 1u, gy);
  if (gy > gy_min) check(gx, gy - 1u);
  if (gy + 1u < gy_max) check(gx, gy + 1u);
  return (max_jump / denom) > max_rel_grad;
}

// Groups floor-plane observations into range-stratified bins and computes the
// 30%-70% trimmed centroid per bin so foreground obstacles in the lower frame
// cannot bias the affine slope or intercept.
std::vector<FloorAnchorSample> BuildTrimmedFloorBins(
    const std::vector<FloorAnchorSample>& samples) {
  std::vector<FloorAnchorSample> bins_out;
  if (samples.size() < kMinFloorAnchorSamples) return bins_out;

  double y_min = samples[0].y;
  double y_max = samples[0].y;
  for (const auto& s : samples) {
    y_min = std::min(y_min, s.y);
    y_max = std::max(y_max, s.y);
  }

  const size_t num_bins =
      (y_max - y_min > kMinAnchorDepthValue) ? kFloorBinCount : 1u;
  std::vector<std::vector<FloorAnchorSample>> buckets(num_bins);
  const double y_span = std::max(y_max - y_min, kMinAnchorDepthValue);
  for (const auto& s : samples) {
    size_t b = 0;
    if (num_bins > 1u) {
      const double frac = (s.y - y_min) / y_span;
      b = std::min(num_bins - 1u,
                   static_cast<size_t>(
                       std::floor(frac * static_cast<double>(num_bins))));
    }
    buckets[b].push_back(s);
  }

  bins_out.reserve(num_bins);
  for (auto& bucket : buckets) {
    if (bucket.size() < kMinSamplesPerFloorBin) continue;
    std::sort(bucket.begin(), bucket.end(),
              [](const FloorAnchorSample& a, const FloorAnchorSample& b) {
                return a.d < b.d;
              });
    const size_t lo = static_cast<size_t>(std::floor(
        static_cast<double>(bucket.size() - 1u) * kFloorTrimLowQuantile));
    const size_t hi = static_cast<size_t>(std::ceil(
        static_cast<double>(bucket.size() - 1u) * kFloorTrimHighQuantile));
    double sum_d = 0.0;
    double sum_y = 0.0;
    double sum_z = 0.0;
    size_t cnt = 0;
    for (size_t i = lo; i <= hi && i < bucket.size(); ++i) {
      sum_d += bucket[i].d;
      sum_y += bucket[i].y;
      sum_z += bucket[i].z_floor_m;
      ++cnt;
    }
    if (cnt > 0u) {
      const double inv_cnt = 1.0 / static_cast<double>(cnt);
      bins_out.push_back(FloorAnchorSample{
          .d = sum_d * inv_cnt,
          .y = sum_y * inv_cnt,
          .z_floor_m = sum_z * inv_cnt,
      });
    }
  }
  return bins_out;
}

// Sanity-gates a candidate affine calibration (a, b) against calibrated floor
// bins: requires positive slope, positive predicted ranges on >= 60% of bins,
// and median floor Z residual <= kMaxJointFitFloorMedianErrM.
bool CheckFloorFlatnessGate(double a, double b, bool is_inverse_depth,
                            double cam_z_m,
                            const std::vector<FloorAnchorSample>& floor_bins) {
  if (!std::isfinite(a) || !std::isfinite(b) || a < kMinScaleSlope ||
      a > kMaxScaleSlope || floor_bins.empty() || !std::isfinite(cam_z_m) ||
      cam_z_m < kMinFloorCameraHeightM) {
    return false;
  }
  std::vector<double> z_errs;
  z_errs.reserve(floor_bins.size());
  for (const auto& bin : floor_bins) {
    const double pred_y = a * bin.d + b;
    if (!std::isfinite(pred_y) || pred_y <= kMinValidInverseDepthDenom) {
      continue;
    }
    const double z_pred_m = is_inverse_depth ? (1.0 / pred_y) : pred_y;
    if (!std::isfinite(z_pred_m) || z_pred_m <= 0.0 ||
        bin.z_floor_m <= kMinAnchorDepthValue) {
      continue;
    }
    const double z_robot_err =
        std::abs(cam_z_m * (1.0 - z_pred_m / bin.z_floor_m));
    if (std::isfinite(z_robot_err)) {
      z_errs.push_back(z_robot_err);
    }
  }
  if (static_cast<double>(z_errs.size()) <
      static_cast<double>(floor_bins.size()) * kMinJointFitValidBinFraction) {
    return false;
  }
  std::sort(z_errs.begin(), z_errs.end());
  return z_errs[z_errs.size() / 2u] <= kMaxJointFitFloorMedianErrM;
}

bool IsValidSlamMapConfig(const SlamMapConfig& cfg, std::string* error) {
  auto check_finite_range = [&](const char* name, double v, double lo,
                                double hi) -> bool {
    if (!std::isfinite(v) || v < lo || v > hi) {
      if (error) {
        *error = std::string("slam.") + name + " out of valid range";
      }
      return false;
    }
    return true;
  };
  if (!check_finite_range("field_length_m", cfg.field_length_m,
                          kMinSlamFieldDimensionM, kMaxSlamFieldDimensionM) ||
      !check_finite_range("field_width_m", cfg.field_width_m,
                          kMinSlamFieldDimensionM, kMaxSlamFieldDimensionM) ||
      !check_finite_range("grid_resolution_m", cfg.grid_resolution_m,
                          kMinSlamGridResolutionM, kMaxSlamGridResolutionM) ||
      !check_finite_range("voxel_size_m", cfg.voxel_size_m, kMinSlamVoxelSizeM,
                          kMaxSlamVoxelSizeM) ||
      !check_finite_range("min_obstacle_z_m", cfg.min_obstacle_z_m,
                          kMinSlamMinObstacleZM, kMaxSlamMinObstacleZM) ||
      !check_finite_range("max_obstacle_z_m", cfg.max_obstacle_z_m,
                          kMinSlamMaxObstacleZM, kMaxSlamMaxObstacleZM) ||
      !check_finite_range("min_range_m", cfg.min_range_m, kMinSlamMinRangeM,
                          kMaxSlamMinRangeM) ||
      !check_finite_range("max_range_m", cfg.max_range_m, kMinSlamMaxRangeM,
                          kMaxSlamMaxRangeM) ||
      !check_finite_range("decay_half_life_s", cfg.decay_half_life_s,
                          kMinSlamDecayHalfLifeS, kMaxSlamDecayHalfLifeS) ||
      !check_finite_range("max_depth_edge_grad", cfg.max_depth_edge_grad,
                          kMinSlamMaxDepthEdgeGrad,
                          kMaxSlamMaxDepthEdgeGrad) ||
      !check_finite_range("fallback_depth_scale_m", cfg.fallback_depth_scale_m,
                          kMinSlamFallbackDepthScaleM,
                          kMaxSlamFallbackDepthScaleM)) {
    return false;
  }
  if (cfg.max_voxels < kMinSlamMaxVoxels ||
      cfg.max_voxels > kMaxSlamMaxVoxels) {
    if (error) *error = "slam.max_voxels out of valid range";
    return false;
  }
  if (cfg.sample_stride_px < kMinSlamSampleStridePx ||
      cfg.sample_stride_px > kMaxSlamSampleStridePx) {
    if (error) *error = "slam.sample_stride_px out of valid range";
    return false;
  }
  if (cfg.min_voxel_hits < kMinSlamMinVoxelHits ||
      cfg.min_voxel_hits > kMaxSlamMinVoxelHits) {
    if (error) *error = "slam.min_voxel_hits out of valid range";
    return false;
  }
  if (!(cfg.max_obstacle_z_m > cfg.min_obstacle_z_m)) {
    if (error) *error = "slam.max_obstacle_z_m must be > slam.min_obstacle_z_m";
    return false;
  }
  if (!(cfg.max_range_m > cfg.min_range_m)) {
    if (error) *error = "slam.max_range_m must be > slam.min_range_m";
    return false;
  }
  return true;
}

bool IsFiniteNumber(const nlohmann::json& j, double* out) {
  if (!j.is_number()) return false;
  const double v = j.get<double>();
  if (!std::isfinite(v)) return false;
  *out = v;
  return true;
}

uint32_t FrameModeToWireId(std::string_view mode) noexcept {
  if (mode == "field") return kSlamFrameModeIdField;
  if (mode == "local_camera") return kSlamFrameModeIdLocalCamera;
  return kSlamFrameModeIdInactive;
}

void AppendLeU32(std::vector<uint8_t>& buf, uint32_t v) {
  for (unsigned i = 0; i < sizeof(uint32_t); ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (i * kBitsPerByte)) & kByteMask));
  }
}

void AppendLeU64(std::vector<uint8_t>& buf, uint64_t v) {
  for (unsigned i = 0; i < sizeof(uint64_t); ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (i * kBitsPerByte)) & kByteMask));
  }
}

void AppendLeF32(std::vector<uint8_t>& buf, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  AppendLeU32(buf, bits);
}

std::string EncodeBase64(const std::vector<uint8_t>& bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + kBase64InputBlockBytes - 1u) /
               kBase64InputBlockBytes) *
              kBase64OutputBlockChars);
  size_t i = 0;
  while (i + 2u < bytes.size()) {
    const uint32_t triple =
        (static_cast<uint32_t>(bytes[i]) << (2u * kBitsPerByte)) |
        (static_cast<uint32_t>(bytes[i + 1u]) << kBitsPerByte) |
        static_cast<uint32_t>(bytes[i + 2u]);
    out.push_back(kAlphabet[(triple >> (3u * kBase64SextetBits)) &
                            kBase64SextetMask]);
    out.push_back(kAlphabet[(triple >> (2u * kBase64SextetBits)) &
                            kBase64SextetMask]);
    out.push_back(kAlphabet[(triple >> kBase64SextetBits) & kBase64SextetMask]);
    out.push_back(kAlphabet[triple & kBase64SextetMask]);
    i += kBase64InputBlockBytes;
  }
  const size_t rem = bytes.size() - i;
  if (rem == 1u) {
    const uint32_t triple =
        static_cast<uint32_t>(bytes[i]) << (2u * kBitsPerByte);
    out.push_back(kAlphabet[(triple >> (3u * kBase64SextetBits)) &
                            kBase64SextetMask]);
    out.push_back(kAlphabet[(triple >> (2u * kBase64SextetBits)) &
                            kBase64SextetMask]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2u) {
    const uint32_t triple =
        (static_cast<uint32_t>(bytes[i]) << (2u * kBitsPerByte)) |
        (static_cast<uint32_t>(bytes[i + 1u]) << kBitsPerByte);
    out.push_back(kAlphabet[(triple >> (3u * kBase64SextetBits)) &
                            kBase64SextetMask]);
    out.push_back(kAlphabet[(triple >> (2u * kBase64SextetBits)) &
                            kBase64SextetMask]);
    out.push_back(kAlphabet[(triple >> kBase64SextetBits) & kBase64SextetMask]);
    out.push_back('=');
  }
  return out;
}

uint8_t LogOddsToCellByte(float log_odds, bool observed) noexcept {
  if (!observed || !std::isfinite(log_odds)) return 0u;
  const double prob = 1.0 / (1.0 + std::exp(-static_cast<double>(log_odds)));
  const int scaled = std::clamp(
      static_cast<int>(std::lround(prob * kOccupancyWireProbSpan)), 0,
      kOccupancyWireProbSpanInt);
  return static_cast<uint8_t>(1 + scaled);
}

void SampleColorFrameRgb(const Frame& frame, uint32_t x, uint32_t y,
                         uint8_t* r_out, uint8_t* g_out, uint8_t* b_out) {
  const uint32_t cx = std::min(x, frame.width() - 1u);
  const uint32_t cy = std::min(y, frame.height() - 1u);
  const uint8_t* row = frame.data() + static_cast<size_t>(cy) * frame.stride();
  switch (frame.format()) {
    case PixelFormat::kGray8: {
      const uint8_t v = row[cx];
      *r_out = v;
      *g_out = v;
      *b_out = v;
      return;
    }
    case PixelFormat::kRgb8: {
      const uint8_t* p = row + static_cast<size_t>(cx) * kRgbBytesPerPixel;
      *r_out = p[0];
      *g_out = p[1];
      *b_out = p[2];
      return;
    }
    case PixelFormat::kBgr8: {
      const uint8_t* p = row + static_cast<size_t>(cx) * kRgbBytesPerPixel;
      *r_out = p[2];
      *g_out = p[1];
      *b_out = p[0];
      return;
    }
    case PixelFormat::kBgra8: {
      const uint8_t* p = row + static_cast<size_t>(cx) * kBgraBytesPerPixel;
      *r_out = p[2];
      *g_out = p[1];
      *b_out = p[0];
      return;
    }
    case PixelFormat::kYuyv: {
      SampleYuyvPixelRgb(row, frame.stride(), cx, r_out, g_out, b_out);
      return;
    }
  }
  *r_out = kNeutralGrayByte;
  *g_out = kNeutralGrayByte;
  *b_out = kNeutralGrayByte;
}

void HeightTintedNeutralRgb(double z_m, double min_z_m, double max_z_m,
                            uint8_t* r_out, uint8_t* g_out, uint8_t* b_out) {
  const double span = std::max(kMinHeightTintSpanM, max_z_m - min_z_m);
  const double t = std::clamp((z_m - min_z_m) / span, 0.0, 1.0);
  *r_out = static_cast<uint8_t>(
      std::lround(kHeightTintRedBase + kHeightTintRedRange * t));
  *g_out = static_cast<uint8_t>(
      std::lround(kHeightTintGreenBase +
                  kHeightTintGreenRange * (1.0 - std::abs(2.0 * t - 1.0))));
  *b_out = static_cast<uint8_t>(
      std::lround(kHeightTintBlueBase - kHeightTintBlueRange * t));
}

bool SampleMedianDepthNeighborhood(const DepthMapResult& depth, double gx_f,
                                   double gy_f, double* out) {
  if (!depth.values || depth.width == 0 || depth.height == 0) return false;
  const int cx = static_cast<int>(std::lround(gx_f));
  const int cy = static_cast<int>(std::lround(gy_f));
  const int w = static_cast<int>(depth.width);
  const int h = static_cast<int>(depth.height);

  std::vector<double> vals;
  vals.reserve(static_cast<size_t>((2 * kTagDepthSampleRadiusPx + 1) *
                                   (2 * kTagDepthSampleRadiusPx + 1)));
  for (int dy = -kTagDepthSampleRadiusPx; dy <= kTagDepthSampleRadiusPx; ++dy) {
    const int y = cy + dy;
    if (y < 0 || y >= h) continue;
    for (int dx = -kTagDepthSampleRadiusPx; dx <= kTagDepthSampleRadiusPx;
         ++dx) {
      const int x = cx + dx;
      if (x < 0 || x >= w) continue;
      const float v = (*depth.values)[static_cast<size_t>(y) * depth.width +
                                      static_cast<size_t>(x)];
      if (std::isfinite(v)) {
        vals.push_back(static_cast<double>(v));
      }
    }
  }
  if (vals.empty()) return false;
  const size_t mid = vals.size() / 2u;
  std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(mid),
                   vals.end());
  *out = vals[mid];
  return true;
}

gpu_apriltags::CameraModel MakeFallbackPinholeModel(uint32_t width,
                                                    uint32_t height) noexcept {
  const double half_fov_rad = 0.5 * kFallbackCameraHfovDeg * kDegToRad;
  const double f =
      (0.5 * static_cast<double>(width)) / std::tan(half_fov_rad);
  return gpu_apriltags::CameraModel::make_pinhole(
      f, f, 0.5 * static_cast<double>(width), 0.5 * static_cast<double>(height),
      static_cast<int>(width), static_cast<int>(height));
}

bool HasUsableCameraModel(const gpu_apriltags::CameraModel& cam) noexcept {
  return cam.width > 0 && cam.height > 0 && std::isfinite(cam.fx) &&
         std::isfinite(cam.fy) && std::isfinite(cam.cx) &&
         std::isfinite(cam.cy) && cam.fx > 0.0 && cam.fy > 0.0;
}

// Clips a 2D segment in double cell coordinates to [0, width-1] x [0, height-1]
// via Liang-Barsky before converting to int and running Bresenham, preventing
// float-to-int UB and unbounded loops when a camera/point lies far outside the
// grid. If `include_end` is false, stops strictly before the unclipped end cell.
void MarkFreeRay2D(double fx0, double fy0, double fx1, double fy1, int width,
                   int height, bool include_end, std::vector<uint8_t>& marks) {
  if (width <= 0 || height <= 0 || !std::isfinite(fx0) ||
      !std::isfinite(fy0) || !std::isfinite(fx1) || !std::isfinite(fy1)) {
    return;
  }
  const double xmin = 0.0;
  const double ymin = 0.0;
  const double xmax = static_cast<double>(width - 1);
  const double ymax = static_cast<double>(height - 1);

  const double dxf = fx1 - fx0;
  const double dyf = fy1 - fy0;
  double t0 = 0.0;
  double t1 = 1.0;
  auto clip_edge = [&](double p, double q) -> bool {
    if (p == 0.0) return q >= 0.0;
    const double r = q / p;
    if (p < 0.0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
    return true;
  };
  if (!clip_edge(-dxf, fx0 - xmin) || !clip_edge(dxf, xmax - fx0) ||
      !clip_edge(-dyf, fy0 - ymin) || !clip_edge(dyf, ymax - fy0)) {
    return;
  }

  const bool end_clipped = (t1 < 1.0);
  const double cx0 = std::clamp(fx0 + t0 * dxf, xmin, xmax);
  const double cy0 = std::clamp(fy0 + t0 * dyf, ymin, ymax);
  const double cx1 = std::clamp(fx0 + t1 * dxf, xmin, xmax);
  const double cy1 = std::clamp(fy0 + t1 * dyf, ymin, ymax);

  const int x0 = static_cast<int>(std::floor(cx0));
  const int y0 = static_cast<int>(std::floor(cy0));
  const int x1 = static_cast<int>(std::floor(cx1));
  const int y1 = static_cast<int>(std::floor(cy1));
  const bool eff_include_end = include_end || end_clipped;

  int dx = std::abs(x1 - x0);
  int dy = -std::abs(y1 - y0);
  const int sx = (x0 < x1) ? 1 : -1;
  const int sy = (y0 < y1) ? 1 : -1;
  int err = dx + dy;
  int x = x0;
  int y = y0;
  const int max_steps = dx - dy + 2;
  for (int step = 0; step < max_steps; ++step) {
    const bool at_end = (x == x1 && y == y1);
    if (at_end && !eff_include_end) break;
    if (x >= 0 && x < width && y >= 0 && y < height) {
      const size_t idx =
          static_cast<size_t>(y) * static_cast<size_t>(width) +
          static_cast<size_t>(x);
      if (marks[idx] == kCellMarkNone) {
        marks[idx] = kCellMarkFree;
      }
    }
    if (at_end) break;
    const int e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y += sy;
    }
  }
}

}  // namespace

nlohmann::json SlamMapConfig::ToJson() const {
  return {
      {"field_length_m", field_length_m},
      {"field_width_m", field_width_m},
      {"grid_resolution_m", grid_resolution_m},
      {"voxel_size_m", voxel_size_m},
      {"max_voxels", max_voxels},
      {"min_obstacle_z_m", min_obstacle_z_m},
      {"max_obstacle_z_m", max_obstacle_z_m},
      {"min_range_m", min_range_m},
      {"max_range_m", max_range_m},
      {"decay_half_life_s", decay_half_life_s},
      {"sample_stride_px", sample_stride_px},
      {"max_depth_edge_grad", max_depth_edge_grad},
      {"min_voxel_hits", min_voxel_hits},
      {"fallback_depth_scale_m", fallback_depth_scale_m},
  };
}

bool SlamMapConfig::ApplyJsonPatch(const nlohmann::json& j,
                                   std::string* error) {
  if (!j.is_object()) {
    if (error) *error = "slam config must be a JSON object";
    return false;
  }
  SlamMapConfig next = *this;

  auto parse_double = [&](const char* key, double min_v, double max_v,
                          double* dst) -> bool {
    if (!j.contains(key)) return true;
    double v = 0.0;
    if (!IsFiniteNumber(j[key], &v) || v < min_v || v > max_v) {
      if (error) {
        *error = std::string("slam.") + key + " must be finite in [" +
                 std::to_string(min_v) + ", " + std::to_string(max_v) + "]";
      }
      return false;
    }
    *dst = v;
    return true;
  };

  if (!parse_double("field_length_m", kMinSlamFieldDimensionM,
                    kMaxSlamFieldDimensionM, &next.field_length_m) ||
      !parse_double("field_width_m", kMinSlamFieldDimensionM,
                    kMaxSlamFieldDimensionM, &next.field_width_m) ||
      !parse_double("grid_resolution_m", kMinSlamGridResolutionM,
                    kMaxSlamGridResolutionM, &next.grid_resolution_m) ||
      !parse_double("voxel_size_m", kMinSlamVoxelSizeM, kMaxSlamVoxelSizeM,
                    &next.voxel_size_m) ||
      !parse_double("min_obstacle_z_m", kMinSlamMinObstacleZM,
                    kMaxSlamMinObstacleZM, &next.min_obstacle_z_m) ||
      !parse_double("max_obstacle_z_m", kMinSlamMaxObstacleZM,
                    kMaxSlamMaxObstacleZM, &next.max_obstacle_z_m) ||
      !parse_double("min_range_m", kMinSlamMinRangeM, kMaxSlamMinRangeM,
                    &next.min_range_m) ||
      !parse_double("max_range_m", kMinSlamMaxRangeM, kMaxSlamMaxRangeM,
                    &next.max_range_m) ||
      !parse_double("decay_half_life_s", kMinSlamDecayHalfLifeS,
                    kMaxSlamDecayHalfLifeS, &next.decay_half_life_s) ||
      !parse_double("max_depth_edge_grad", kMinSlamMaxDepthEdgeGrad,
                    kMaxSlamMaxDepthEdgeGrad, &next.max_depth_edge_grad) ||
      !parse_double("fallback_depth_scale_m", kMinSlamFallbackDepthScaleM,
                    kMaxSlamFallbackDepthScaleM,
                    &next.fallback_depth_scale_m)) {
    return false;
  }

  if (j.contains("max_voxels")) {
    if (!j["max_voxels"].is_number_integer()) {
      if (error) *error = "slam.max_voxels must be an integer";
      return false;
    }
    const int64_t mv = j["max_voxels"].get<int64_t>();
    if (mv < static_cast<int64_t>(kMinSlamMaxVoxels) ||
        mv > static_cast<int64_t>(kMaxSlamMaxVoxels)) {
      if (error) {
        *error = "slam.max_voxels must be in [" +
                 std::to_string(kMinSlamMaxVoxels) + ", " +
                 std::to_string(kMaxSlamMaxVoxels) + "]";
      }
      return false;
    }
    next.max_voxels = static_cast<uint32_t>(mv);
  }

  if (j.contains("sample_stride_px")) {
    if (!j["sample_stride_px"].is_number_integer()) {
      if (error) *error = "slam.sample_stride_px must be an integer";
      return false;
    }
    const int64_t st = j["sample_stride_px"].get<int64_t>();
    if (st < kMinSlamSampleStridePx || st > kMaxSlamSampleStridePx) {
      if (error) {
        *error = "slam.sample_stride_px must be in [" +
                 std::to_string(kMinSlamSampleStridePx) + ", " +
                 std::to_string(kMaxSlamSampleStridePx) + "]";
      }
      return false;
    }
    next.sample_stride_px = static_cast<int>(st);
  }

  if (j.contains("min_voxel_hits")) {
    if (!j["min_voxel_hits"].is_number_integer()) {
      if (error) *error = "slam.min_voxel_hits must be an integer";
      return false;
    }
    const int64_t mh = j["min_voxel_hits"].get<int64_t>();
    if (mh < static_cast<int64_t>(kMinSlamMinVoxelHits) ||
        mh > static_cast<int64_t>(kMaxSlamMinVoxelHits)) {
      if (error) {
        *error = "slam.min_voxel_hits must be in [" +
                 std::to_string(kMinSlamMinVoxelHits) + ", " +
                 std::to_string(kMaxSlamMinVoxelHits) + "]";
      }
      return false;
    }
    next.min_voxel_hits = static_cast<uint32_t>(mh);
  }

  if (!(next.max_obstacle_z_m > next.min_obstacle_z_m)) {
    if (error) {
      *error = "slam.max_obstacle_z_m must be > slam.min_obstacle_z_m";
    }
    return false;
  }
  if (!(next.max_range_m > next.min_range_m)) {
    if (error) *error = "slam.max_range_m must be > slam.min_range_m";
    return false;
  }

  *this = next;
  return true;
}

nlohmann::json SlamSummary::ToJson() const {
  return {
      {"active", active},
      {"frame_mode", frame_mode},
      {"scale_method", scale_method},
      {"scale_confidence", std::isfinite(scale_confidence) ? scale_confidence : 0.0},
      {"scale_factor", std::isfinite(scale_factor) ? scale_factor : 1.0},
      {"scale_shift", std::isfinite(scale_shift) ? scale_shift : 0.0},
      {"integrated_frames", integrated_frames},
      {"voxel_count", voxel_count},
      {"occupied_cells", occupied_cells},
      {"version", version},
      {"last_update_ns", last_update_ns},
      {"config", config.ToJson()},
  };
}

SlamMapper::SlamMapper(SlamMapConfig config) : config_(config) {
  std::string err;
  if (!IsValidSlamMapConfig(config_, &err)) {
    throw std::invalid_argument(err);
  }
  AllocateGridForModeLocked("field");
  frame_mode_ = "inactive";
}

void SlamMapper::AllocateGridForModeLocked(const std::string& mode) {
  double extent_x = config_.field_length_m;
  double extent_y = config_.field_width_m;
  if (mode == "local_camera") {
    grid_origin_x_m_ = kLocalSlamGridOriginXM;
    grid_origin_y_m_ = kLocalSlamGridOriginYM;
    extent_x = kLocalSlamGridLengthM;
    extent_y = kLocalSlamGridWidthM;
  } else {
    grid_origin_x_m_ = field_origin_x_m_;
    grid_origin_y_m_ = field_origin_y_m_;
  }
  const double res = std::clamp(config_.grid_resolution_m,
                                kMinSlamGridResolutionM,
                                kMaxSlamGridResolutionM);
  grid_width_ = std::clamp(
      static_cast<uint32_t>(std::ceil(extent_x / res)), 1u,
      kMaxGridCellsPerAxis);
  grid_height_ = std::clamp(
      static_cast<uint32_t>(std::ceil(extent_y / res)), 1u,
      kMaxGridCellsPerAxis);
  const size_t total =
      static_cast<size_t>(grid_width_) * static_cast<size_t>(grid_height_);
  grid_log_odds_.assign(total, 0.0f);
  grid_observed_.assign(total, 0u);
  frame_cell_marks_.assign(total, kCellMarkNone);
}

void SlamMapper::ClearMapDataLocked() {
  std::fill(grid_log_odds_.begin(), grid_log_odds_.end(), 0.0f);
  std::fill(grid_observed_.begin(), grid_observed_.end(), 0u);
  voxels_.clear();
  trail_.clear();
  last_grid_decay_ns_ = 0;
  mode_integrated_frames_ = 0;
}

float SlamMapper::ComputeDecayFactorLocked(int64_t from_ns,
                                           int64_t to_ns) const noexcept {
  if (config_.decay_half_life_s <= 0.0 || from_ns <= 0 || to_ns <= from_ns) {
    return 1.0f;
  }
  const double dt_s = static_cast<double>(to_ns - from_ns) * kSecondsPerNs;
  return static_cast<float>(
      std::exp(-std::numbers::ln2 * dt_s / config_.decay_half_life_s));
}

bool SlamMapper::IsVoxelEmittableLocked(const VoxelEntry& v,
                                        int64_t eff_now) const noexcept {
  if (!std::isfinite(v.x_m) || !std::isfinite(v.y_m) || !std::isfinite(v.z_m)) {
    return false;
  }
  const float decayed_w =
      v.weight * ComputeDecayFactorLocked(v.last_seen_ns, eff_now);
  if (config_.decay_half_life_s > 0.0 && eff_now > 0 &&
      decayed_w < kMinVoxelWeightToKeep) {
    return false;
  }
  if (config_.min_voxel_hits > 1u &&
      mode_integrated_frames_ >= static_cast<uint64_t>(config_.min_voxel_hits)) {
    const float min_w =
        (config_.decay_half_life_s > 0.0)
            ? std::max(kMinVoxelWeightToKeep,
                       static_cast<float>(config_.min_voxel_hits) -
                           kVoxelHitDecayGraceWeight)
            : static_cast<float>(config_.min_voxel_hits);
    if (decayed_w < min_w) return false;
  }
  return true;
}

void SlamMapper::ApplyGridDecayLocked(int64_t now_ns) {
  if (config_.decay_half_life_s <= 0.0) {
    last_grid_decay_ns_ = now_ns;
    return;
  }
  if (last_grid_decay_ns_ <= 0 || now_ns <= last_grid_decay_ns_) {
    last_grid_decay_ns_ = std::max(last_grid_decay_ns_, now_ns);
    return;
  }
  const float factor = ComputeDecayFactorLocked(last_grid_decay_ns_, now_ns);
  last_grid_decay_ns_ = now_ns;
  if (factor >= kDecayNoopThreshold) return;

  const size_t n = grid_log_odds_.size();
  for (size_t i = 0; i < n; ++i) {
    if (!grid_observed_[i]) continue;
    grid_log_odds_[i] *= factor;
    if (std::abs(grid_log_odds_[i]) < kLogOddsUnknownDecayEps) {
      grid_log_odds_[i] = 0.0f;
      grid_observed_[i] = 0u;
    }
  }
}

void SlamMapper::PruneAndCapVoxelsLocked(int64_t now_ns) {
  if (config_.decay_half_life_s > 0.0 && now_ns > 0) {
    for (auto it = voxels_.begin(); it != voxels_.end();) {
      const float factor =
          ComputeDecayFactorLocked(it->second.last_seen_ns, now_ns);
      if (it->second.weight * factor < kMinVoxelWeightToKeep) {
        it = voxels_.erase(it);
      } else {
        ++it;
      }
    }
  }

  if (voxels_.size() > config_.max_voxels) {
    std::vector<std::pair<int64_t, VoxelKey>> ages;
    ages.reserve(voxels_.size());
    for (const auto& [k, v] : voxels_) {
      ages.emplace_back(v.last_seen_ns, k);
    }
    const size_t to_evict = voxels_.size() - config_.max_voxels;
    std::nth_element(
        ages.begin(), ages.begin() + static_cast<ptrdiff_t>(to_evict),
        ages.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < to_evict; ++i) {
      voxels_.erase(ages[i].second);
    }
  }
}

uint32_t SlamMapper::CountOccupiedCellsLocked(
    float decay_factor) const noexcept {
  uint32_t occ = 0;
  const size_t n = grid_log_odds_.size();
  for (size_t i = 0; i < n; ++i) {
    if (!grid_observed_[i]) continue;
    const float decayed = grid_log_odds_[i] * decay_factor;
    if (decayed >= kLogOddsOccupiedThreshold) ++occ;
  }
  return occ;
}

void SlamMapper::IntegrateDepth(const SlamDepthInput& input) {
  const auto& depth = input.depth;
  if (!depth.valid || !depth.values || depth.width == 0 || depth.height == 0) {
    return;
  }
  const size_t expected_elems =
      static_cast<size_t>(depth.width) * static_cast<size_t>(depth.height);
  if (depth.values->size() < expected_elems) return;

  const int64_t now_ns = (input.now_ns > 0) ? input.now_ns : steady_now_ns();

  const bool has_valid_pose =
      input.robot_pose_field.has_value() &&
      IsValidPose3d(*input.robot_pose_field);
  const bool has_valid_ext = HasValidExtrinsics(input.extrinsics);
  const bool has_cam_model = HasUsableCameraModel(input.camera_model);
  const bool use_field_mode =
      has_valid_pose && input.calibrated && has_valid_ext && has_cam_model;

  const gpu_apriltags::CameraModel active_cam =
      (input.calibrated && has_cam_model)
          ? input.camera_model
          : (has_cam_model
                 ? input.camera_model
                 : MakeFallbackPinholeModel(depth.width, depth.height));

  // Source image dimensions and normalized un-letterboxing ROI.
  const double cam_w = static_cast<double>(active_cam.width);
  const double cam_h = static_cast<double>(active_cam.height);
  double roi_x = 0.0;
  double roi_y = 0.0;
  double roi_w = 1.0;
  double roi_h = 1.0;
  ResolveValidDepthRoi(depth, &roi_x, &roi_y, &roi_w, &roi_h);
  const double roi_x_end = roi_x + roi_w;
  const double roi_y_end = roi_y + roi_h;
  const uint32_t gx_roi_min = static_cast<uint32_t>(
      std::clamp(std::floor(roi_x * static_cast<double>(depth.width)), 0.0,
                 static_cast<double>(depth.width)));
  const uint32_t gx_roi_max = static_cast<uint32_t>(
      std::clamp(std::ceil(roi_x_end * static_cast<double>(depth.width)), 0.0,
                 static_cast<double>(depth.width)));
  const uint32_t gy_roi_min = static_cast<uint32_t>(
      std::clamp(std::floor(roi_y * static_cast<double>(depth.height)), 0.0,
                 static_cast<double>(depth.height)));
  const uint32_t gy_roi_max = static_cast<uint32_t>(
      std::clamp(std::ceil(roi_y_end * static_cast<double>(depth.height)), 0.0,
                 static_cast<double>(depth.height)));

  // World-from-camera SE(3) transform:
  //   - field mode: T_field_robot * T_robot_cam (WPILib field NWU)
  //   - local_camera mode: T_robot_cam if extrinsics valid, else pure optical->NWU
  gpu_apriltags::SE3 T_world_cam;
  if (use_field_mode) {
    const gpu_apriltags::SE3 T_field_robot = input.robot_pose_field->ToSE3();
    const gpu_apriltags::SE3 T_robot_cam = input.extrinsics->ToRobotFromCamera();
    T_world_cam = T_field_robot * T_robot_cam;
  } else if (has_valid_ext) {
    T_world_cam = input.extrinsics->ToRobotFromCamera();
  } else {
    T_world_cam.R = kRotationNwuFromOptical;
    T_world_cam.t = {0.0, 0.0, 0.0};
  }

  const std::string cam_key =
      input.camera_key.empty() ? "default" : input.camera_key;
  const bool is_metric = (depth.unit == "meters");
  const bool is_inverse_depth = (depth.unit == "inverse_depth");
  const bool has_floor_reference = (use_field_mode || has_valid_ext);

  // --------------------------------------------------------------------------
  // 1. Snapshot config under lock; scan BOTH AprilTag and calibrated floor-
  //    plane anchors off-lock (AGENTS.md §5: never hold mutexes across scans).
  // --------------------------------------------------------------------------
  SlamMapConfig cfg{};
  uint64_t snap_reset_epoch = 0;
  {
    std::lock_guard lock(mu_);
    cfg = config_;
    snap_reset_epoch = reset_epoch_;
  }

  std::vector<std::pair<double, double>> tag_anchors;  // (d_tag, target_y)
  std::vector<FloorAnchorSample> floor_samples;
  double floor_cam_z_m = 0.0;
  if (!is_metric) {
    // AprilTag range anchor(s), mapped cleanly through the un-letterbox ROI.
    if (!input.tags.empty()) {
      tag_anchors.reserve(input.tags.size());
      for (const auto& tag : input.tags) {
        if (!tag.valid || !tag.T_cam_tag.has_value()) continue;
        const double z_true_m = tag.T_cam_tag->t[2];
        if (!std::isfinite(z_true_m) || z_true_m < cfg.min_range_m ||
            z_true_m > cfg.max_range_m) {
          continue;
        }
        const double u = tag.center_px[0];
        const double v = tag.center_px[1];
        if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
            u >= cam_w || v >= cam_h) {
          continue;
        }
        const double dx_norm = roi_x + (u / cam_w) * roi_w;
        const double dy_norm = roi_y + (v / cam_h) * roi_h;
        const double gx =
            dx_norm * static_cast<double>(depth.width) - kPixelCenterOffsetPx;
        const double gy =
            dy_norm * static_cast<double>(depth.height) - kPixelCenterOffsetPx;
        double d_tag = 0.0;
        if (!SampleMedianDepthNeighborhood(depth, gx, gy, &d_tag) ||
            !std::isfinite(d_tag)) {
          continue;
        }
        const double y_target = is_inverse_depth ? (1.0 / z_true_m) : z_true_m;
        tag_anchors.emplace_back(d_tag, y_target);
      }
    }

    // ALWAYS scan calibrated lower-frame floor-plane anchors when extrinsics
    // are valid so co-range AprilTags + floor can jointly solve true affine
    // (a, b) instead of locking shift b = 0.
    if (input.calibrated && has_valid_ext && has_cam_model) {
      const gpu_apriltags::SE3 T_robot_cam =
          input.extrinsics->ToRobotFromCamera();
      floor_cam_z_m = T_robot_cam.t[2];
      if (std::isfinite(floor_cam_z_m) &&
          floor_cam_z_m >= kMinFloorCameraHeightM) {
        const double floor_y_norm_start =
            roi_y + kFloorScanStartYFraction * roi_h;
        const uint32_t y_start = std::max(
            gy_roi_min,
            static_cast<uint32_t>(std::floor(
                floor_y_norm_start * static_cast<double>(depth.height))));
        const uint32_t step =
            static_cast<uint32_t>(std::max(1, cfg.sample_stride_px));
        floor_samples.reserve(kInitialFloorSamplesReserve);

        for (uint32_t gy = y_start; gy < gy_roi_max; gy += step) {
          const double dy_norm =
              (static_cast<double>(gy) + kPixelCenterOffsetPx) /
              static_cast<double>(depth.height);
          if (dy_norm < floor_y_norm_start || dy_norm > roi_y_end) continue;
          const double v = ((dy_norm - roi_y) / roi_h) * cam_h;
          for (uint32_t gx = gx_roi_min; gx < gx_roi_max; gx += step) {
            const double dx_norm =
                (static_cast<double>(gx) + kPixelCenterOffsetPx) /
                static_cast<double>(depth.width);
            if (dx_norm < roi_x || dx_norm > roi_x_end) continue;
            const float raw_d =
                (*depth.values)[static_cast<size_t>(gy) * depth.width + gx];
            if (!std::isfinite(raw_d) || raw_d <= kMinAnchorDepthValue) {
              continue;
            }
            if (IsDepthDiscontinuity(*depth.values, depth.width, gx_roi_min,
                                     gx_roi_max, gy_roi_min, gy_roi_max, gx, gy,
                                     raw_d, cfg.max_depth_edge_grad)) {
              continue;
            }
            const double u = ((dx_norm - roi_x) / roi_w) * cam_w;
            const auto ray_cam = active_cam.unproject(u, v);
            const auto ray_robot =
                gpu_apriltags::mat3_vec(T_robot_cam.R, ray_cam);
            if (!std::isfinite(ray_robot[2]) ||
                ray_robot[2] >= -kMinFloorRayDownZ) {
              continue;
            }
            const double z_floor_m = -floor_cam_z_m / ray_robot[2];
            if (!std::isfinite(z_floor_m) ||
                z_floor_m < kFloorAnchorMinRangeM ||
                z_floor_m > kFloorAnchorMaxRangeM) {
              continue;
            }
            const double y_floor =
                is_inverse_depth ? (1.0 / z_floor_m) : z_floor_m;
            if (std::isfinite(y_floor)) {
              floor_samples.push_back(FloorAnchorSample{
                  .d = static_cast<double>(raw_d),
                  .y = y_floor,
                  .z_floor_m = z_floor_m,
              });
            }
          }
        }
      }
    }
  }

  const std::vector<FloorAnchorSample> floor_bins =
      BuildTrimmedFloorBins(floor_samples);

  // --------------------------------------------------------------------------
  // 2. Commit affine scale/shift update under brief lock and snapshot params.
  // --------------------------------------------------------------------------
  CameraScaleState resolved_scale{};
  {
    std::lock_guard lock(mu_);
    if (reset_epoch_ != snap_reset_epoch) return;
    cfg = config_;

    CameraScaleState& scale_state = camera_scales_[cam_key];
    if (scale_state.unit != depth.unit) {
      scale_state = CameraScaleState{};
      scale_state.unit = depth.unit;
    }

    if (is_metric) {
      scale_state.method = "metric";
      scale_state.scale = 1.0;
      scale_state.shift = 0.0;
      scale_state.confidence = 1.0;
    } else {
      bool updated_by_tag = false;
      if (!tag_anchors.empty()) {
        double d_min = tag_anchors[0].first;
        double d_max = tag_anchors[0].first;
        for (const auto& [d_val, _] : tag_anchors) {
          d_min = std::min(d_min, d_val);
          d_max = std::max(d_max, d_val);
        }

        double obs_a = 0.0;
        double obs_b = 0.0;
        bool fit_ok = false;
        bool used_joint_tag_floor = false;

        // 2a. Multi-range AprilTags alone: Theil-Sen median slope + intercept.
        if (tag_anchors.size() >= 2u &&
            (d_max - d_min) >= kMinMultiTagDepthSpread) {
          std::vector<double> slopes;
          slopes.reserve(tag_anchors.size() * (tag_anchors.size() - 1u) / 2u);
          for (size_t i = 0; i < tag_anchors.size(); ++i) {
            for (size_t j = i + 1u; j < tag_anchors.size(); ++j) {
              const double dd = tag_anchors[j].first - tag_anchors[i].first;
              if (std::abs(dd) < kMinMultiTagDepthSpread) continue;
              const double s =
                  (tag_anchors[j].second - tag_anchors[i].second) / dd;
              if (std::isfinite(s) && s >= kMinScaleSlope &&
                  s <= kMaxScaleSlope) {
                slopes.push_back(s);
              }
            }
          }
          if (!slopes.empty()) {
            std::sort(slopes.begin(), slopes.end());
            const double cand_a = slopes[slopes.size() / 2u];
            std::vector<double> intercepts;
            intercepts.reserve(tag_anchors.size());
            for (const auto& [d_val, y_val] : tag_anchors) {
              intercepts.push_back(y_val - cand_a * d_val);
            }
            std::sort(intercepts.begin(), intercepts.end());
            const double cand_b = intercepts[intercepts.size() / 2u];
            if (std::isfinite(cand_a) && std::isfinite(cand_b) &&
                cand_a >= kMinScaleSlope) {
              obs_a = cand_a;
              obs_b = cand_b;
              fit_ok = true;
            }
          }
        }

        // 2b. Co-range / single AprilTag(s) + calibrated floor-plane bins:
        //     tag-anchored Theil-Sen affine solve so tag range is exact while
        //     floor bins lock Z = 0 flat (true 2-parameter a, b).
        if (!fit_ok && !floor_bins.empty()) {
          std::vector<double> tag_ds;
          std::vector<double> tag_ys;
          tag_ds.reserve(tag_anchors.size());
          tag_ys.reserve(tag_anchors.size());
          for (const auto& [d_val, y_val] : tag_anchors) {
            tag_ds.push_back(d_val);
            tag_ys.push_back(y_val);
          }
          std::sort(tag_ds.begin(), tag_ds.end());
          std::sort(tag_ys.begin(), tag_ys.end());
          const double d_tag_med = tag_ds[tag_ds.size() / 2u];
          const double y_tag_med = tag_ys[tag_ys.size() / 2u];

          std::vector<double> joint_slopes;
          joint_slopes.reserve(floor_bins.size());
          for (const auto& bin : floor_bins) {
            const double dd = bin.d - d_tag_med;
            if (std::abs(dd) < kMinJointTagFloorDepthSpread) continue;
            const double s = (bin.y - y_tag_med) / dd;
            if (std::isfinite(s) && s >= kMinScaleSlope &&
                s <= kMaxScaleSlope) {
              joint_slopes.push_back(s);
            }
          }
          if (!joint_slopes.empty()) {
            std::sort(joint_slopes.begin(), joint_slopes.end());
            const double cand_a = joint_slopes[joint_slopes.size() / 2u];
            const double cand_b = y_tag_med - cand_a * d_tag_med;
            if (CheckFloorFlatnessGate(cand_a, cand_b, is_inverse_depth,
                                       floor_cam_z_m, floor_bins)) {
              obs_a = cand_a;
              obs_b = cand_b;
              fit_ok = true;
              used_joint_tag_floor = true;
            }
          }
        }

        // 2c. Single-tag (or co-range tag without usable floor spread):
        //     zero-shift ratio fallback (b = 0).
        if (!fit_ok) {
          std::vector<double> ratios;
          ratios.reserve(tag_anchors.size());
          for (const auto& [d_val, y_val] : tag_anchors) {
            if (d_val <= kMinAnchorDepthValue) continue;
            const double s = y_val / d_val;
            if (std::isfinite(s) && s >= kMinScaleSlope &&
                s <= kMaxScaleSlope) {
              ratios.push_back(s);
            }
          }
          if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            obs_a = ratios[ratios.size() / 2u];
            obs_b = 0.0;
            fit_ok = true;
          }
        }

        if (fit_ok) {
          const std::string next_method =
              used_joint_tag_floor ? "apriltag_floor" : "apriltag";
          if (!scale_state.has_apriltag_scale ||
              scale_state.method != next_method) {
            scale_state.scale = obs_a;
            scale_state.shift = obs_b;
          } else {
            scale_state.scale = (1.0 - kScaleEmaAlpha) * scale_state.scale +
                                kScaleEmaAlpha * obs_a;
            scale_state.shift = (1.0 - kScaleEmaAlpha) * scale_state.shift +
                                kScaleEmaAlpha * obs_b;
          }
          scale_state.has_apriltag_scale = true;
          scale_state.last_apriltag_ns =
              std::max(scale_state.last_apriltag_ns, now_ns);
          scale_state.method = next_method;
          const double base_conf =
              kAprilTagSingleTagConfidence +
              (used_joint_tag_floor ? kAprilTagFloorBonusConfidence : 0.0);
          scale_state.confidence = std::min(
              1.0, base_conf +
                       kAprilTagPerExtraTagConfidence *
                           static_cast<double>(tag_anchors.size() - 1u));
          updated_by_tag = true;
        }
      }

      const bool locked_tag_fresh =
          scale_state.has_apriltag_scale && scale_state.last_apriltag_ns > 0 &&
          now_ns >= scale_state.last_apriltag_ns &&
          (now_ns - scale_state.last_apriltag_ns) <= kAprilTagAnchorHoldNs;

      if (!updated_by_tag && !locked_tag_fresh &&
          floor_samples.size() >= kMinFloorAnchorSamples) {
        double obs_a = 0.0;
        double obs_b = 0.0;
        bool floor_fit_ok = false;

        // 2-parameter affine Theil-Sen fit across near/far floor bins when
        // depth spread is sufficient.
        if (floor_bins.size() >= 2u) {
          double d_bin_min = floor_bins[0].d;
          double d_bin_max = floor_bins[0].d;
          for (const auto& bin : floor_bins) {
            d_bin_min = std::min(d_bin_min, bin.d);
            d_bin_max = std::max(d_bin_max, bin.d);
          }
          if ((d_bin_max - d_bin_min) >= kMinFloorAffineDepthSpread) {
            std::vector<double> slopes;
            slopes.reserve(floor_bins.size() * (floor_bins.size() - 1u) / 2u);
            for (size_t i = 0; i < floor_bins.size(); ++i) {
              for (size_t j = i + 1u; j < floor_bins.size(); ++j) {
                const double dd = floor_bins[j].d - floor_bins[i].d;
                if (std::abs(dd) < kMinMultiTagDepthSpread) continue;
                const double s = (floor_bins[j].y - floor_bins[i].y) / dd;
                if (std::isfinite(s) && s >= kMinScaleSlope &&
                    s <= kMaxScaleSlope) {
                  slopes.push_back(s);
                }
              }
            }
            if (!slopes.empty()) {
              std::sort(slopes.begin(), slopes.end());
              const double cand_a = slopes[slopes.size() / 2u];
              std::vector<double> intercepts;
              intercepts.reserve(floor_bins.size());
              for (const auto& bin : floor_bins) {
                intercepts.push_back(bin.y - cand_a * bin.d);
              }
              std::sort(intercepts.begin(), intercepts.end());
              const double cand_b = intercepts[intercepts.size() / 2u];
              if (CheckFloorFlatnessGate(cand_a, cand_b, is_inverse_depth,
                                         floor_cam_z_m, floor_bins)) {
                obs_a = cand_a;
                obs_b = cand_b;
                floor_fit_ok = true;
              }
            }
          }
        }

        // Zero-shift trimmed ratio fallback when floor depth spread is narrow.
        if (!floor_fit_ok) {
          std::vector<double> floor_scales;
          floor_scales.reserve(floor_samples.size());
          for (const auto& s : floor_samples) {
            if (s.d <= kMinAnchorDepthValue) continue;
            const double ratio = s.y / s.d;
            if (std::isfinite(ratio) && ratio >= kMinScaleSlope &&
                ratio <= kMaxScaleSlope) {
              floor_scales.push_back(ratio);
            }
          }
          if (floor_scales.size() >= kMinFloorAnchorSamples) {
            std::sort(floor_scales.begin(), floor_scales.end());
            const size_t lo_idx = static_cast<size_t>(
                std::floor(static_cast<double>(floor_scales.size() - 1u) *
                           kFloorTrimLowQuantile));
            const size_t hi_idx = static_cast<size_t>(
                std::ceil(static_cast<double>(floor_scales.size() - 1u) *
                          kFloorTrimHighQuantile));
            double sum = 0.0;
            size_t cnt = 0;
            for (size_t i = lo_idx; i <= hi_idx && i < floor_scales.size();
                 ++i) {
              sum += floor_scales[i];
              ++cnt;
            }
            if (cnt > 0u) {
              const double robust_s = sum / static_cast<double>(cnt);
              if (std::isfinite(robust_s) && robust_s >= kMinScaleSlope) {
                obs_a = robust_s;
                obs_b = 0.0;
                floor_fit_ok = true;
              }
            }
          }
        }

        if (floor_fit_ok) {
          if (!scale_state.has_floor_scale ||
              scale_state.method != "floor_plane") {
            scale_state.scale = obs_a;
            scale_state.shift = obs_b;
          } else {
            scale_state.scale = (1.0 - kScaleEmaAlpha) * scale_state.scale +
                                kScaleEmaAlpha * obs_a;
            scale_state.shift = (1.0 - kScaleEmaAlpha) * scale_state.shift +
                                kScaleEmaAlpha * obs_b;
          }
          scale_state.has_floor_scale = true;
          scale_state.method = "floor_plane";
          scale_state.confidence = kFloorPlaneScaleConfidence;
        }
      }

      if (!scale_state.has_apriltag_scale && !scale_state.has_floor_scale) {
        scale_state.method = "uncalibrated_relative";
        scale_state.scale = cfg.fallback_depth_scale_m;
        scale_state.shift = 0.0;
        scale_state.confidence = kFallbackRelativeConfidence;
      }
    }
    resolved_scale = scale_state;
  }

  // --------------------------------------------------------------------------
  // 3. Full-frame 3D back-projection + edge/sky/ROI filtering + RGB sampling
  //    completely off-lock.
  // --------------------------------------------------------------------------
  double fb_lo = static_cast<double>(depth.p10_value);
  double fb_hi = static_cast<double>(depth.p90_value);
  if (!std::isfinite(fb_lo) || !std::isfinite(fb_hi) ||
      fb_hi - fb_lo < kMinDepthNormalizationSpan) {
    fb_lo = static_cast<double>(depth.min_value);
    fb_hi = static_cast<double>(depth.max_value);
  }
  const double fb_span = std::max(fb_hi - fb_lo, kMinDepthNormalizationSpan);
  const double fb_max_range_m = std::max(
      cfg.min_range_m + kMinFallbackRangeGapM,
      std::min(cfg.max_range_m, cfg.fallback_depth_scale_m));

  const double raw_disp_span =
      (std::isfinite(depth.max_value) && std::isfinite(depth.min_value))
          ? std::max(0.0, static_cast<double>(depth.max_value) -
                              static_cast<double>(depth.min_value))
          : 0.0;
  const bool apply_sky_filter =
      is_inverse_depth && raw_disp_span > kMinDepthNormalizationSpan;
  const double sky_low_disp_thresh =
      static_cast<double>(depth.min_value) +
      kSkyLowDisparityMargin * raw_disp_span;
  const double proj_grid_z_offset_m =
      has_floor_reference ? 0.0 : kLocalCameraNominalHeightM;

  auto raw_depth_to_z_m = [&](double d) -> double {
    if (resolved_scale.method == "metric") {
      return d;
    }
    if (resolved_scale.method == "apriltag" ||
        resolved_scale.method == "apriltag_floor" ||
        resolved_scale.method == "floor_plane") {
      if (is_inverse_depth) {
        const double denom = resolved_scale.scale * d + resolved_scale.shift;
        if (!std::isfinite(denom) || denom <= kMinValidInverseDepthDenom) {
          return std::numeric_limits<double>::quiet_NaN();
        }
        return 1.0 / denom;
      }
      return resolved_scale.scale * d + resolved_scale.shift;
    }
    const double t = std::clamp((d - fb_lo) / fb_span, 0.0, 1.0);
    if (is_inverse_depth) {
      return fb_max_range_m - t * (fb_max_range_m - cfg.min_range_m);
    }
    return cfg.min_range_m + t * (fb_max_range_m - cfg.min_range_m);
  };

  const bool has_color =
      (input.color_frame != nullptr && input.color_frame->holds_image());
  const uint32_t stride =
      static_cast<uint32_t>(std::max(1, cfg.sample_stride_px));
  const size_t est_pts =
      static_cast<size_t>((depth.width + stride - 1u) / stride) *
      static_cast<size_t>((depth.height + stride - 1u) / stride);
  std::vector<ProjectedSlamPoint> projected;
  projected.reserve(est_pts);

  for (uint32_t gy = gy_roi_min; gy < gy_roi_max; gy += stride) {
    const double dy_norm =
        (static_cast<double>(gy) + kPixelCenterOffsetPx) /
        static_cast<double>(depth.height);
    if (dy_norm < roi_y || dy_norm > roi_y_end) continue;
    const double ny = (dy_norm - roi_y) / roi_h;
    const double v = ny * cam_h;
    const uint32_t color_y =
        has_color
            ? std::min(input.color_frame->height() - 1u,
                       static_cast<uint32_t>(
                           std::clamp(ny, 0.0, 1.0) *
                           static_cast<double>(input.color_frame->height())))
            : 0u;
    for (uint32_t gx = gx_roi_min; gx < gx_roi_max; gx += stride) {
      const double dx_norm =
          (static_cast<double>(gx) + kPixelCenterOffsetPx) /
          static_cast<double>(depth.width);
      if (dx_norm < roi_x || dx_norm > roi_x_end) continue;

      const float raw_d =
          (*depth.values)[static_cast<size_t>(gy) * depth.width + gx];
      if (!std::isfinite(raw_d)) continue;

      if (IsDepthDiscontinuity(*depth.values, depth.width, gx_roi_min,
                               gx_roi_max, gy_roi_min, gy_roi_max, gx, gy,
                               raw_d, cfg.max_depth_edge_grad)) {
        continue;
      }

      const double z_m = raw_depth_to_z_m(static_cast<double>(raw_d));
      if (!std::isfinite(z_m) || z_m < cfg.min_range_m ||
          z_m > cfg.max_range_m) {
        continue;
      }

      const double nx = (dx_norm - roi_x) / roi_w;
      const double u = nx * cam_w;
      const auto ray_cam = active_cam.unproject(u, v);
      const gpu_apriltags::Vec3 p_cam{ray_cam[0] * z_m, ray_cam[1] * z_m, z_m};
      const gpu_apriltags::Vec3 p_world = T_world_cam.transform_point(p_cam);
      if (!std::isfinite(p_world[0]) || !std::isfinite(p_world[1]) ||
          !std::isfinite(p_world[2])) {
        continue;
      }

      if (apply_sky_filter &&
          static_cast<double>(raw_d) <= sky_low_disp_thresh) {
        const auto ray_world = gpu_apriltags::mat3_vec(T_world_cam.R, ray_cam);
        const double z_eff_m = p_world[2] + proj_grid_z_offset_m;
        if (z_eff_m > cfg.max_obstacle_z_m ||
            ray_world[2] > kSkyUpwardRayMinZ) {
          continue;
        }
      }

      uint8_t r = kNeutralGrayByte;
      uint8_t g = kNeutralGrayByte;
      uint8_t b = kNeutralGrayByte;
      if (has_color) {
        const uint32_t color_x = std::min(
            input.color_frame->width() - 1u,
            static_cast<uint32_t>(
                std::clamp(nx, 0.0, 1.0) *
                static_cast<double>(input.color_frame->width())));
        SampleColorFrameRgb(*input.color_frame, color_x, color_y, &r, &g, &b);
      } else {
        HeightTintedNeutralRgb(p_world[2], cfg.min_obstacle_z_m,
                               cfg.max_obstacle_z_m, &r, &g, &b);
      }
      projected.push_back(ProjectedSlamPoint{
          static_cast<float>(p_world[0]),
          static_cast<float>(p_world[1]),
          static_cast<float>(p_world[2]),
          r,
          g,
          b,
      });
    }
  }

  // --------------------------------------------------------------------------
  // 4. Commit projected points into 2D occupancy grid & 3D voxel map under lock.
  // --------------------------------------------------------------------------
  std::lock_guard lock(mu_);
  if (reset_epoch_ != snap_reset_epoch) return;

  const std::string target_mode = use_field_mode ? "field" : "local_camera";
  if (frame_mode_ != target_mode) {
    ClearMapDataLocked();
    AllocateGridForModeLocked(target_mode);
    frame_mode_ = target_mode;
  }

  ApplyGridDecayLocked(now_ns);

  last_scale_method_ = resolved_scale.method;
  last_scale_confidence_ = resolved_scale.confidence;
  last_scale_factor_ = resolved_scale.scale;
  last_scale_shift_ = resolved_scale.shift;

  std::fill(frame_cell_marks_.begin(), frame_cell_marks_.end(), kCellMarkNone);

  const double res = config_.grid_resolution_m;
  const double inv_res = 1.0 / res;
  const double inv_voxel = 1.0 / config_.voxel_size_m;
  const int gw = static_cast<int>(grid_width_);
  const int gh = static_cast<int>(grid_height_);
  const double grid_z_offset_m =
      has_floor_reference ? 0.0 : kLocalCameraNominalHeightM;

  const double cam_cell_xf = (T_world_cam.t[0] - grid_origin_x_m_) * inv_res;
  const double cam_cell_yf = (T_world_cam.t[1] - grid_origin_y_m_) * inv_res;
  const double max_voxel_z_m = config_.max_obstacle_z_m + kMaxVoxelZMarginM;
  const double field_min_x = field_origin_x_m_ - kFieldVoxelBoundsMarginM;
  const double field_max_x =
      field_origin_x_m_ + config_.field_length_m + kFieldVoxelBoundsMarginM;
  const double field_min_y = field_origin_y_m_ - kFieldVoxelBoundsMarginM;
  const double field_max_y =
      field_origin_y_m_ + config_.field_width_m + kFieldVoxelBoundsMarginM;

  for (const auto& pt : projected) {
    const double px = static_cast<double>(pt.x_m);
    const double py = static_cast<double>(pt.y_m);
    const double pz = static_cast<double>(pt.z_m);

    // 2D occupancy grid update (with Z-slice obstacle gating + clipped raycast).
    const double hit_xf = (px - grid_origin_x_m_) * inv_res;
    const double hit_yf = (py - grid_origin_y_m_) * inv_res;
    const bool in_grid =
        std::isfinite(hit_xf) && std::isfinite(hit_yf) && hit_xf >= 0.0 &&
        hit_xf < static_cast<double>(gw) && hit_yf >= 0.0 &&
        hit_yf < static_cast<double>(gh);
    const double z_for_grid_m = pz + grid_z_offset_m;

    if (z_for_grid_m >= config_.min_obstacle_z_m &&
        z_for_grid_m <= config_.max_obstacle_z_m) {
      MarkFreeRay2D(cam_cell_xf, cam_cell_yf, hit_xf, hit_yf, gw, gh,
                    /*include_end=*/false, frame_cell_marks_);
      if (in_grid) {
        const int hit_x = static_cast<int>(std::floor(hit_xf));
        const int hit_y = static_cast<int>(std::floor(hit_yf));
        const size_t idx =
            static_cast<size_t>(hit_y) * static_cast<size_t>(gw) +
            static_cast<size_t>(hit_x);
        frame_cell_marks_[idx] = kCellMarkHit;
      }
    } else if (z_for_grid_m < config_.min_obstacle_z_m) {
      // Floor observation confirms free space along ray up to floor cell.
      MarkFreeRay2D(cam_cell_xf, cam_cell_yf, hit_xf, hit_yf, gw, gh,
                    /*include_end=*/true, frame_cell_marks_);
    }

    // 3D voxel height & field-perimeter gating (drops underground ghosts,
    // high ceiling/sky blobs, and out-of-arena projections).
    if (z_for_grid_m < kMinVoxelZM || z_for_grid_m > max_voxel_z_m) {
      continue;
    }
    if (use_field_mode && (px < field_min_x || px > field_max_x ||
                           py < field_min_y || py > field_max_y)) {
      continue;
    }

    // 3D voxel map update (running weighted mean position & RGB).
    const double vx = std::floor(px * inv_voxel);
    const double vy = std::floor(py * inv_voxel);
    const double vz = std::floor(pz * inv_voxel);
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
        std::abs(vx) > kMaxVoxelIndexMagnitude ||
        std::abs(vy) > kMaxVoxelIndexMagnitude ||
        std::abs(vz) > kMaxVoxelIndexMagnitude) {
      continue;
    }
    const VoxelKey key{
        static_cast<int32_t>(vx),
        static_cast<int32_t>(vy),
        static_cast<int32_t>(vz),
    };
    auto [it, inserted] = voxels_.try_emplace(key);
    auto& vox = it->second;
    if (inserted) {
      vox.x_m = pt.x_m;
      vox.y_m = pt.y_m;
      vox.z_m = pt.z_m;
      vox.r = static_cast<float>(pt.r);
      vox.g = static_cast<float>(pt.g);
      vox.b = static_cast<float>(pt.b);
      vox.weight = 1.0f;
      vox.last_seen_ns = now_ns;
    } else {
      const float decayed_w =
          vox.weight * ComputeDecayFactorLocked(vox.last_seen_ns, now_ns);
      const float new_w = std::min(kMaxVoxelWeight, decayed_w + 1.0f);
      const float alpha = 1.0f / std::max(1.0f, decayed_w + 1.0f);
      vox.x_m += alpha * (pt.x_m - vox.x_m);
      vox.y_m += alpha * (pt.y_m - vox.y_m);
      vox.z_m += alpha * (pt.z_m - vox.z_m);
      vox.r += alpha * (static_cast<float>(pt.r) - vox.r);
      vox.g += alpha * (static_cast<float>(pt.g) - vox.g);
      vox.b += alpha * (static_cast<float>(pt.b) - vox.b);
      vox.weight = new_w;
      vox.last_seen_ns = std::max(vox.last_seen_ns, now_ns);
    }
  }

  // Commit per-frame occupancy log-odds marks (hit dominates free within frame).
  const size_t total_cells = grid_log_odds_.size();
  for (size_t i = 0; i < total_cells; ++i) {
    if (frame_cell_marks_[i] == kCellMarkHit) {
      grid_log_odds_[i] =
          std::clamp(grid_log_odds_[i] + kLogOddsHit, kLogOddsMin, kLogOddsMax);
      grid_observed_[i] = 1u;
    } else if (frame_cell_marks_[i] == kCellMarkFree) {
      grid_log_odds_[i] = std::clamp(grid_log_odds_[i] + kLogOddsMiss,
                                     kLogOddsMin, kLogOddsMax);
      grid_observed_[i] = 1u;
    }
  }

  PruneAndCapVoxelsLocked(now_ns);

  // Append robot pose to trajectory trail in field mode (spaced >= 0.10 m).
  if (use_field_mode) {
    const Pose2d p2 = input.robot_pose_field->ToPose2d();
    if (std::isfinite(p2.x_m) && std::isfinite(p2.y_m) &&
        std::isfinite(p2.yaw_rad)) {
      bool should_add = trail_.empty();
      if (!should_add) {
        const auto& last = trail_.back();
        should_add = std::hypot(p2.x_m - last[0], p2.y_m - last[1]) >=
                     kSlamTrailMinSpacingM;
      }
      if (should_add) {
        if (trail_.size() >= kSlamMaxTrailPoints) {
          trail_.pop_front();
        }
        trail_.push_back({p2.x_m, p2.y_m, p2.yaw_rad});
      }
    }
  }

  ++integrated_frames_;
  ++mode_integrated_frames_;
  ++version_;
  last_update_ns_ = std::max(last_update_ns_, now_ns);
}

SlamSummary SlamMapper::GetSummary(int64_t now_ns) const {
  std::lock_guard lock(mu_);
  const int64_t eff_now = (now_ns > 0) ? now_ns : last_update_ns_;
  const float grid_decay =
      ComputeDecayFactorLocked(last_grid_decay_ns_, eff_now);

  uint32_t live_voxels = 0;
  for (const auto& [_, v] : voxels_) {
    if (IsVoxelEmittableLocked(v, eff_now)) {
      ++live_voxels;
    }
  }

  SlamSummary s;
  s.active = (frame_mode_ != "inactive" && integrated_frames_ > 0);
  s.frame_mode = frame_mode_;
  s.scale_method = last_scale_method_;
  s.scale_confidence = last_scale_confidence_;
  s.scale_factor = last_scale_factor_;
  s.scale_shift = last_scale_shift_;
  s.integrated_frames = integrated_frames_;
  s.voxel_count = live_voxels;
  s.occupied_cells = CountOccupiedCellsLocked(grid_decay);
  s.version = version_;
  s.last_update_ns = last_update_ns_;
  s.config = config_;
  return s;
}

nlohmann::json SlamMapper::GetGridJson(int64_t now_ns) const {
  // Snapshot raw grid arrays + trail under lock; run logistic encoding,
  // base64 encoding, and JSON serialization off-lock.
  uint64_t version = 0;
  bool active = false;
  std::string frame_mode;
  std::string scale_method;
  double scale_confidence = 0.0;
  double scale_factor = 1.0;
  double scale_shift = 0.0;
  double origin_x_m = 0.0;
  double origin_y_m = 0.0;
  double resolution_m = kDefaultSlamGridResolutionM;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t voxel_count = 0;
  uint64_t integrated_frames = 0;
  float grid_decay = 1.0f;
  std::vector<std::array<double, 3>> trail_copy;
  std::vector<float> log_odds_copy;
  std::vector<uint8_t> observed_copy;

  {
    std::lock_guard lock(mu_);
    const int64_t eff_now = (now_ns > 0) ? now_ns : last_update_ns_;
    grid_decay = ComputeDecayFactorLocked(last_grid_decay_ns_, eff_now);

    version = version_;
    active = (frame_mode_ != "inactive" && integrated_frames_ > 0);
    frame_mode = frame_mode_;
    scale_method = last_scale_method_;
    scale_confidence = last_scale_confidence_;
    scale_factor = last_scale_factor_;
    scale_shift = last_scale_shift_;
    origin_x_m = grid_origin_x_m_;
    origin_y_m = grid_origin_y_m_;
    resolution_m = config_.grid_resolution_m;
    width = grid_width_;
    height = grid_height_;
    integrated_frames = integrated_frames_;
    trail_copy.assign(trail_.begin(), trail_.end());
    log_odds_copy = grid_log_odds_;
    observed_copy = grid_observed_;

    for (const auto& [_, v] : voxels_) {
      if (IsVoxelEmittableLocked(v, eff_now)) {
        ++voxel_count;
      }
    }
  }

  uint32_t occupied_cells = 0;
  const size_t n = log_odds_copy.size();
  std::vector<uint8_t> encoded_cells(n, 0u);
  for (size_t i = 0; i < n; ++i) {
    if (!observed_copy[i]) continue;
    const float decayed = log_odds_copy[i] * grid_decay;
    if (std::abs(decayed) < kLogOddsUnknownDecayEps) continue;
    if (decayed >= kLogOddsOccupiedThreshold) ++occupied_cells;
    encoded_cells[i] = LogOddsToCellByte(decayed, /*observed=*/true);
  }

  nlohmann::json trail_arr = nlohmann::json::array();
  for (const auto& pt : trail_copy) {
    trail_arr.push_back({pt[0], pt[1], pt[2]});
  }

  return {
      {"version", version},
      {"active", active},
      {"frame_mode", frame_mode},
      {"scale_method", scale_method},
      {"scale_confidence", scale_confidence},
      {"scale_factor", scale_factor},
      {"scale_shift", scale_shift},
      {"origin_x_m", origin_x_m},
      {"origin_y_m", origin_y_m},
      {"resolution_m", resolution_m},
      {"width", width},
      {"height", height},
      {"occupied_cells", occupied_cells},
      {"voxel_count", voxel_count},
      {"integrated_frames", integrated_frames},
      {"trail", std::move(trail_arr)},
      {"cells_b64", EncodeBase64(encoded_cells)},
  };
}

std::vector<uint8_t> SlamMapper::EncodeCloudBinary(int64_t now_ns) const {
  struct SnapshotPoint {
    float x_m;
    float y_m;
    float z_m;
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t confidence;
  };

  uint32_t frame_mode_id = kSlamFrameModeIdInactive;
  uint64_t version = 0;
  float voxel_size_m = static_cast<float>(kDefaultSlamVoxelSizeM);
  float min_z_m = 0.0f;
  float max_z_m = 0.0f;
  std::vector<SnapshotPoint> points;

  {
    std::lock_guard lock(mu_);
    const int64_t eff_now = (now_ns > 0) ? now_ns : last_update_ns_;
    frame_mode_id = FrameModeToWireId(frame_mode_);
    version = version_;
    voxel_size_m = static_cast<float>(config_.voxel_size_m);

    points.reserve(voxels_.size());
    bool has_z = false;
    for (const auto& [_, v] : voxels_) {
      if (!IsVoxelEmittableLocked(v, eff_now)) {
        continue;
      }
      const float decayed_w =
          v.weight * ComputeDecayFactorLocked(v.last_seen_ns, eff_now);
      const float conf_norm =
          std::clamp(decayed_w / kFullConfidenceVoxelWeight, 0.0f, 1.0f);
      const uint8_t conf_byte = static_cast<uint8_t>(std::clamp(
          static_cast<int>(std::lround(conf_norm * kMaxColorByteFloat)), 1,
          kMaxRgbByte));
      const uint8_t r = static_cast<uint8_t>(
          std::clamp(static_cast<int>(std::lround(v.r)), 0, kMaxRgbByte));
      const uint8_t g = static_cast<uint8_t>(
          std::clamp(static_cast<int>(std::lround(v.g)), 0, kMaxRgbByte));
      const uint8_t b = static_cast<uint8_t>(
          std::clamp(static_cast<int>(std::lround(v.b)), 0, kMaxRgbByte));

      if (!has_z) {
        min_z_m = v.z_m;
        max_z_m = v.z_m;
        has_z = true;
      } else {
        min_z_m = std::min(min_z_m, v.z_m);
        max_z_m = std::max(max_z_m, v.z_m);
      }
      points.push_back(SnapshotPoint{v.x_m, v.y_m, v.z_m, r, g, b, conf_byte});
    }
  }

  std::vector<uint8_t> out;
  out.reserve(kSlamCloudHeaderBytes + points.size() * kSlamCloudPointBytes);
  // Header (32 bytes)
  out.insert(out.end(), kSlamCloudMagic.begin(), kSlamCloudMagic.end());
  AppendLeU32(out, frame_mode_id);
  AppendLeU64(out, version);
  AppendLeU32(out, static_cast<uint32_t>(points.size()));
  AppendLeF32(out, voxel_size_m);
  AppendLeF32(out, min_z_m);
  AppendLeF32(out, max_z_m);

  // Point records (16 bytes each)
  for (const auto& pt : points) {
    AppendLeF32(out, pt.x_m);
    AppendLeF32(out, pt.y_m);
    AppendLeF32(out, pt.z_m);
    out.push_back(pt.r);
    out.push_back(pt.g);
    out.push_back(pt.b);
    out.push_back(pt.confidence);
  }
  return out;
}

void SlamMapper::Reset() {
  std::lock_guard lock(mu_);
  ClearMapDataLocked();
  camera_scales_.clear();
  frame_mode_ = "inactive";
  last_scale_method_ = "uncalibrated_relative";
  last_scale_confidence_ = 0.0;
  last_scale_factor_ = 1.0;
  last_scale_shift_ = 0.0;
  integrated_frames_ = 0;
  last_update_ns_ = 0;
  ++reset_epoch_;
  ++version_;
}

void SlamMapper::SetFieldBounds(double length_m, double width_m,
                                double origin_x_m, double origin_y_m) {
  if (!std::isfinite(length_m) || !std::isfinite(width_m) ||
      !std::isfinite(origin_x_m) || !std::isfinite(origin_y_m) ||
      length_m < kMinSlamFieldDimensionM ||
      length_m > kMaxSlamFieldDimensionM ||
      width_m < kMinSlamFieldDimensionM || width_m > kMaxSlamFieldDimensionM) {
    return;
  }
  std::lock_guard lock(mu_);
  const bool changed = (config_.field_length_m != length_m ||
                        config_.field_width_m != width_m ||
                        field_origin_x_m_ != origin_x_m ||
                        field_origin_y_m_ != origin_y_m);
  config_.field_length_m = length_m;
  config_.field_width_m = width_m;
  field_origin_x_m_ = origin_x_m;
  field_origin_y_m_ = origin_y_m;
  if (changed && frame_mode_ != "local_camera") {
    ClearMapDataLocked();
    AllocateGridForModeLocked("field");
    ++reset_epoch_;
    ++version_;
  }
}

void SlamMapper::SetFieldLayout(const FieldLayout& layout) {
  SetFieldBounds(layout.length_m, layout.width_m, layout.min_x_m(),
                 layout.min_y_m());
}

bool SlamMapper::UpdateConfig(const nlohmann::json& patch, std::string* error) {
  std::lock_guard lock(mu_);
  SlamMapConfig next = config_;
  if (!next.ApplyJsonPatch(patch, error)) {
    return false;
  }

  const bool grid_rebuilt =
      (next.grid_resolution_m != config_.grid_resolution_m ||
       next.field_length_m != config_.field_length_m ||
       next.field_width_m != config_.field_width_m);
  const bool voxel_rebuilt = (next.voxel_size_m != config_.voxel_size_m);
  config_ = next;

  if (grid_rebuilt) {
    AllocateGridForModeLocked(frame_mode_ == "local_camera" ? "local_camera"
                                                            : "field");
    last_grid_decay_ns_ = 0;
  }
  if (voxel_rebuilt) {
    // Re-quantize existing voxels into the updated leaf resolution.
    std::unordered_map<VoxelKey, VoxelEntry, VoxelKeyHash> requantized;
    requantized.reserve(voxels_.size());
    const double inv_voxel = 1.0 / config_.voxel_size_m;
    for (const auto& [_, v] : voxels_) {
      const double vx = std::floor(static_cast<double>(v.x_m) * inv_voxel);
      const double vy = std::floor(static_cast<double>(v.y_m) * inv_voxel);
      const double vz = std::floor(static_cast<double>(v.z_m) * inv_voxel);
      if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
          std::abs(vx) > kMaxVoxelIndexMagnitude ||
          std::abs(vy) > kMaxVoxelIndexMagnitude ||
          std::abs(vz) > kMaxVoxelIndexMagnitude) {
        continue;
      }
      const VoxelKey k{
          static_cast<int32_t>(vx),
          static_cast<int32_t>(vy),
          static_cast<int32_t>(vz),
      };
      auto [it, inserted] = requantized.try_emplace(k, v);
      if (!inserted && v.last_seen_ns > it->second.last_seen_ns) {
        it->second = v;
      }
    }
    voxels_ = std::move(requantized);
  }
  if (voxels_.size() > config_.max_voxels) {
    PruneAndCapVoxelsLocked(last_update_ns_);
  }
  ++version_;
  return true;
}

SlamMapConfig SlamMapper::GetConfig() const {
  std::lock_guard lock(mu_);
  return config_;
}

}  // namespace vision
