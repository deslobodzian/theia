#include "core/persistence.hpp"
#include "core/frame.hpp"
#include "core/pipeline_stage.hpp"
#include "core/time.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <unordered_set>
#include <unistd.h>

namespace vision {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

// Intrinsic matrix K tolerance checks (zero skew/bottom row, K[2,2] == 1).
constexpr double kCameraMatrixSkewTol = 1e-3;
constexpr double kCameraMatrixZeroTol = 1e-6;
constexpr double kZeroDistCoeffTol = 1e-12;

// Non-folding camera model physical plausibility and monotonicity checks.
constexpr double kMinFocalLengthRatio = 0.15;
constexpr double kMaxFocalLengthRatio = 10.0;
constexpr double kPrincipalPointMarginRatio = 0.25;
constexpr double kFisheyeObsRadiusMargin = 1.05;
constexpr double kFisheyeMinProbeRadius = 1e-4;
constexpr double kFisheyeDefaultProbeRadiusRatio = 0.35;
constexpr int kFisheyeProbeAngleCount = 8;
constexpr double kMaxUnprojectRoundTripErrorPx = 2.0;
constexpr double kMaxCornerRayRadius = 25.0;
constexpr int kBrownConradyMonotoneSteps = 4;
constexpr int kFisheyeMonotoneSteps = 8;
constexpr double kMinDistortionJacobianDet = 0.05;

// FNV-1a 64-bit hash parameters (canonical config dirty detection).
constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

// OpenCV matrix element type code for 64-bit IEEE float (CV_64F == 6).
constexpr int kOpenCvCv64FType = 6;
constexpr mode_t kConfigFilePermissions = 0644;
constexpr int kConfigJsonIndentSpaces = 2;
// Retry bound when creating a unique O_EXCL temporary file for atomic config save.
constexpr int kMaxSaveTempFileAttempts = 32;
// Printable ASCII bounds for NT4 topic path validation (0x20..0x7E).
constexpr unsigned char kMinPrintableAscii = 0x20u;
constexpr unsigned char kAsciiDel = 0x7Fu;
constexpr size_t kMinNonEmptyNt4TopicLen = 2u;

double NormalizeAngleRad(double rad) noexcept {
  if (rad >= -std::numbers::pi && rad <= std::numbers::pi) return rad;
  return std::clamp(std::remainder(rad, kTwoPi), -std::numbers::pi,
                    std::numbers::pi);
}

bool IsFiniteNumber(const nlohmann::json& j, double* out) {
  if (!j.is_number()) return false;
  const double v = j.get<double>();
  if (!std::isfinite(v)) return false;
  if (out) *out = v;
  return true;
}

std::string DistortionModelToString(gpu_apriltags::DistortionModel m) {
  switch (m) {
    case gpu_apriltags::DistortionModel::None:
      return "pinhole";
    case gpu_apriltags::DistortionModel::BrownConrady:
      return "brown_conrady";
    case gpu_apriltags::DistortionModel::KannalaBrandt:
      return "kannala_brandt";
  }
  return "pinhole";
}

bool DistortionModelFromString(std::string_view s,
                               gpu_apriltags::DistortionModel* out) {
  if (!out) return false;
  if (s == "pinhole" || s == "none" || s == "None") {
    *out = gpu_apriltags::DistortionModel::None;
    return true;
  }
  if (s == "brown_conrady" || s == "BrownConrady" || s == "opencv" ||
      s == "plumb_bob" || s == "radtan" || s == "rational_polynomial") {
    *out = gpu_apriltags::DistortionModel::BrownConrady;
    return true;
  }
  if (s == "kannala_brandt" || s == "KannalaBrandt" || s == "fisheye" ||
      s == "equidistant") {
    *out = gpu_apriltags::DistortionModel::KannalaBrandt;
    return true;
  }
  return false;
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

bool ParseCameraMatrix3x3(const nlohmann::json& mat, double& fx, double& fy,
                          double& cx, double& cy, std::string* error,
                          const char* field_name) {
  if (!mat.is_object()) {
    if (error) *error = std::string(field_name) + " must be a JSON object";
    return false;
  }
  if (!mat.contains("rows") || !mat["rows"].is_number_integer() ||
      !mat.contains("cols") || !mat["cols"].is_number_integer() ||
      mat["rows"].get<int64_t>() != 3 || mat["cols"].get<int64_t>() != 3) {
    if (error) *error = std::string(field_name) + " must have rows=3 and cols=3";
    return false;
  }
  if (!mat.contains("data") || !mat["data"].is_array() ||
      mat["data"].size() != 9) {
    if (error) *error = std::string(field_name) + ".data must be a 9-element array";
    return false;
  }
  double d[9]{};
  for (size_t i = 0; i < 9; ++i) {
    if (!IsFiniteNumber(mat["data"][i], &d[i])) {
      if (error) {
        *error = std::string(field_name) + ".data contains non-finite value";
      }
      return false;
    }
  }
  if (!(d[0] > 0.0) || !(d[4] > 0.0)) {
    if (error) *error = std::string(field_name) + " fx and fy must be positive";
    return false;
  }
  if (std::abs(d[1]) > kCameraMatrixSkewTol ||
      std::abs(d[3]) > kCameraMatrixZeroTol ||
      std::abs(d[6]) > kCameraMatrixZeroTol ||
      std::abs(d[7]) > kCameraMatrixZeroTol ||
      std::abs(d[8] - 1.0) > kCameraMatrixSkewTol) {
    if (error) {
      *error = std::string(field_name) +
               " must be a standard pinhole intrinsic matrix [fx,0,cx; 0,fy,cy; 0,0,1]";
    }
    return false;
  }
  fx = d[0];
  cx = d[2];
  fy = d[4];
  cy = d[5];
  return true;
}

bool ParseDistCoeffsVector(const nlohmann::json& vec,
                           std::vector<double>& coeffs, std::string* error,
                           const char* field_name) {
  if (!vec.is_object()) {
    if (error) *error = std::string(field_name) + " must be a JSON object";
    return false;
  }
  if (!vec.contains("data") || !vec["data"].is_array()) {
    if (error) *error = std::string(field_name) + ".data must be an array";
    return false;
  }
  const auto& arr = vec["data"];
  if (vec.contains("rows") || vec.contains("cols")) {
    if (!vec.contains("rows") || !vec["rows"].is_number_integer() ||
        !vec.contains("cols") || !vec["cols"].is_number_integer()) {
      if (error) {
        *error = std::string(field_name) + " rows and cols must be integers";
      }
      return false;
    }
    const int64_t r = vec["rows"].get<int64_t>();
    const int64_t c = vec["cols"].get<int64_t>();
    if (r <= 0 || c <= 0 || (r != 1 && c != 1) ||
        static_cast<uint64_t>(r) > arr.size() ||
        static_cast<uint64_t>(c) > arr.size() ||
        static_cast<uint64_t>(r) * static_cast<uint64_t>(c) != arr.size()) {
      if (error) {
        *error = std::string(field_name) +
                 " rows/cols dimensions do not match data length";
      }
      return false;
    }
  }
  coeffs.resize(arr.size());
  for (size_t i = 0; i < arr.size(); ++i) {
    if (!IsFiniteNumber(arr[i], &coeffs[i])) {
      if (error) {
        *error = std::string(field_name) + ".data contains non-finite value";
      }
      return false;
    }
  }
  return true;
}

std::vector<double> DistCoeffsVectorForModel(
    const gpu_apriltags::CameraModel& cam) {
  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    return {cam.fisheye_k[0], cam.fisheye_k[1], cam.fisheye_k[2],
            cam.fisheye_k[3]};
  }
  if (cam.distortion_model == gpu_apriltags::DistortionModel::None) {
    return {0.0, 0.0, 0.0, 0.0, 0.0};
  }
  if (cam.k4 != 0.0 || cam.k5 != 0.0 || cam.k6 != 0.0) {
    return {cam.k1, cam.k2, cam.p1, cam.p2, cam.k3, cam.k4, cam.k5, cam.k6};
  }
  return {cam.k1, cam.k2, cam.p1, cam.p2, cam.k3};
}

bool ApplyDistCoeffsToModel(gpu_apriltags::DistortionModel model,
                            const std::vector<double>& coeffs,
                            gpu_apriltags::CameraModel& cam,
                            std::string* error) {
  cam.distortion_model = model;
  if (model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    if (coeffs.size() != 4) {
      if (error) {
        *error = "Kannala-Brandt fisheye distortion requires exactly 4 coefficients (k1..k4)";
      }
      return false;
    }
    cam.fisheye_k = {coeffs[0], coeffs[1], coeffs[2], coeffs[3]};
    return true;
  }
  if (model == gpu_apriltags::DistortionModel::None) {
    if (!coeffs.empty() && coeffs.size() != 4 && coeffs.size() != 5 &&
        coeffs.size() != 8) {
      if (error) *error = "invalid pinhole dist_coeffs length";
      return false;
    }
    for (double v : coeffs) {
      if (std::abs(v) > kZeroDistCoeffTol) {
        if (error) {
          *error = "pinhole distortion_model cannot have non-zero distortion coefficients";
        }
        return false;
      }
    }
    return true;
  }
  // BrownConrady
  if (coeffs.empty()) {
    cam.distortion_model = gpu_apriltags::DistortionModel::None;
    return true;
  }
  if (coeffs.size() != 4 && coeffs.size() != 5 && coeffs.size() != 8) {
    if (error) {
      *error = "Brown-Conrady distortion requires 4, 5, or 8 coefficients";
    }
    return false;
  }
  cam.k1 = coeffs[0];
  cam.k2 = coeffs[1];
  cam.p1 = coeffs[2];
  cam.p2 = coeffs[3];
  if (coeffs.size() >= 5) cam.k3 = coeffs[4];
  if (coeffs.size() == 8) {
    cam.k4 = coeffs[5];
    cam.k5 = coeffs[6];
    cam.k6 = coeffs[7];
  }
  return true;
}

uint64_t Fnv1a64(std::string_view data) noexcept {
  uint64_t hash = kFnv1a64OffsetBasis;
  for (unsigned char c : data) {
    hash ^= static_cast<uint64_t>(c);
    hash *= kFnv1a64Prime;
  }
  return hash;
}

bool WriteAllFd(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

std::string QualityLabelFromReprojError(double reproj_error_px) {
  if (!std::isfinite(reproj_error_px) || reproj_error_px < 0.0) {
    return "Unknown";
  }
  if (reproj_error_px < kGoodCalibrationRmsThresholdPx) return "Good";
  if (reproj_error_px < kPoorCalibrationRmsThresholdPx) return "Fair";
  return "Poor";
}

bool IsPoorCalibrationQuality(const CalibrationRecord& rec) noexcept {
  // Fail closed on unknown/corrupt quality labels and non-finite RMS values.
  if (rec.quality_label != "Good" && rec.quality_label != "Fair" &&
      rec.quality_label != "Unknown") {
    return true;
  }
  if (!std::isfinite(rec.reproj_error_px) ||
      rec.reproj_error_px >= kPoorCalibrationRmsThresholdPx) {
    return true;
  }
  if (!std::isfinite(rec.held_out_reproj_error_px) ||
      rec.held_out_reproj_error_px >= kPoorCalibrationRmsThresholdPx) {
    return true;
  }
  return false;
}

bool ValidateNonFoldingCameraModel(
    const gpu_apriltags::CameraModel& cam,
    const std::vector<std::array<double, 2>>& extra_check_points,
    std::string* err) {
  const double W = static_cast<double>(cam.width);
  const double H = static_cast<double>(cam.height);
  if (!(W > 0.0 && H > 0.0) || !std::isfinite(cam.fx) ||
      !std::isfinite(cam.fy) || !std::isfinite(cam.cx) ||
      !std::isfinite(cam.cy)) {
    if (err) *err = "non-finite camera intrinsics";
    return false;
  }
  if (cam.fx < kMinFocalLengthRatio * W || cam.fx > kMaxFocalLengthRatio * W ||
      cam.fy < kMinFocalLengthRatio * H || cam.fy > kMaxFocalLengthRatio * H) {
    if (err) *err = "focal length out of physically plausible bounds";
    return false;
  }
  if (cam.cx < -kPrincipalPointMarginRatio * W ||
      cam.cx > (1.0 + kPrincipalPointMarginRatio) * W ||
      cam.cy < -kPrincipalPointMarginRatio * H ||
      cam.cy > (1.0 + kPrincipalPointMarginRatio) * H) {
    if (err) *err = "principal point outside plausible bounds";
    return false;
  }

  std::vector<std::array<double, 2>> check_pts;
  if (cam.distortion_model != gpu_apriltags::DistortionModel::KannalaBrandt) {
    check_pts = {
        {0.5 * W, 0.0},
        {W - 1.0, 0.5 * H},
        {0.5 * W, H - 1.0},
        {0.0, 0.5 * H},
        {0.0, 0.0},
        {W - 1.0, 0.0},
        {W - 1.0, H - 1.0},
        {0.0, H - 1.0},
    };
  } else if (!extra_check_points.empty()) {
    double max_obs_rd = 0.0;
    check_pts.reserve(extra_check_points.size() + kFisheyeProbeAngleCount);
    for (const auto& pt : extra_check_points) {
      check_pts.push_back(pt);
      const double rd =
          std::hypot((pt[0] - cam.cx) / cam.fx, (pt[1] - cam.cy) / cam.fy);
      max_obs_rd = std::max(max_obs_rd, rd);
    }
    const double margin_rd = max_obs_rd * kFisheyeObsRadiusMargin;
    if (margin_rd > kFisheyeMinProbeRadius) {
      const double angle_step =
          kTwoPi / static_cast<double>(kFisheyeProbeAngleCount);
      for (int k = 0; k < kFisheyeProbeAngleCount; ++k) {
        const double ang = static_cast<double>(k) * angle_step;
        const double u = std::clamp(cam.cx + cam.fx * margin_rd * std::cos(ang),
                                    0.0, W - 1.0);
        const double v = std::clamp(cam.cy + cam.fy * margin_rd * std::sin(ang),
                                    0.0, H - 1.0);
        check_pts.push_back({u, v});
      }
    }
  } else {
    // Imported fisheye model with no sample points: probe center + 8-point
    // interior circle covering 70% of the inscribed image radius.
    const double radius = kFisheyeDefaultProbeRadiusRatio * std::min(W, H);
    check_pts.push_back({std::clamp(cam.cx, 0.0, W - 1.0),
                         std::clamp(cam.cy, 0.0, H - 1.0)});
    const double angle_step =
        kTwoPi / static_cast<double>(kFisheyeProbeAngleCount);
    for (int k = 0; k < kFisheyeProbeAngleCount; ++k) {
      const double ang = static_cast<double>(k) * angle_step;
      const double u = std::clamp(cam.cx + radius * std::cos(ang), 0.0, W - 1.0);
      const double v = std::clamp(cam.cy + radius * std::sin(ang), 0.0, H - 1.0);
      check_pts.push_back({u, v});
    }
  }

  double max_ray_r = 0.0;
  for (const auto& uv : check_pts) {
    const auto ray = cam.unproject(uv[0], uv[1]);
    if (!std::isfinite(ray[0]) || !std::isfinite(ray[1]) ||
        !std::isfinite(ray[2]) || !(ray[2] > 0.0)) {
      if (err) *err = "camera model failed unproject validity check";
      return false;
    }
    const auto pr = cam.project(ray);
    if (!pr.valid ||
        std::hypot(pr.u - uv[0], pr.v - uv[1]) > kMaxUnprojectRoundTripErrorPx) {
      if (err) *err = "camera model folds or fails corner unproject round-trip";
      return false;
    }
    max_ray_r = std::max(max_ray_r, std::hypot(ray[0], ray[1]));
  }
  if (!std::isfinite(max_ray_r) || max_ray_r > kMaxCornerRayRadius) {
    if (err) *err = "camera model corner unprojection diverges";
    return false;
  }

  if (cam.distortion_model == gpu_apriltags::DistortionModel::BrownConrady) {
    const std::array<std::array<double, 2>, 4> corners = {{
        {0.0, 0.0},
        {W - 1.0, 0.0},
        {W - 1.0, H - 1.0},
        {0.0, H - 1.0},
    }};
    for (int c = 0; c < 4; ++c) {
      const auto ray = cam.unproject(corners[static_cast<size_t>(c)][0],
                                     corners[static_cast<size_t>(c)][1]);
      double prev_r_px = -1.0;
      for (int s = 1; s <= kBrownConradyMonotoneSteps; ++s) {
        const double frac =
            static_cast<double>(s) /
            static_cast<double>(kBrownConradyMonotoneSteps);
        const double nx = frac * ray[0];
        const double ny = frac * ray[1];
        double xd = 0.0, yd = 0.0;
        std::array<double, 4> Jd{};
        cam.distort_normalized(nx, ny, xd, yd, &Jd);
        const double det_j = Jd[0] * Jd[3] - Jd[1] * Jd[2];
        if (!std::isfinite(det_j) || det_j <= kMinDistortionJacobianDet) {
          if (err) *err = "Brown-Conrady model folds inside image frame";
          return false;
        }
        const double r_px = std::hypot(cam.fx * xd, cam.fy * yd);
        if (!std::isfinite(r_px) || r_px <= prev_r_px) {
          if (err) *err = "Brown-Conrady distortion is non-monotone";
          return false;
        }
        prev_r_px = r_px;
      }
    }
  } else if (cam.distortion_model ==
             gpu_apriltags::DistortionModel::KannalaBrandt) {
    const double max_theta = std::atan(max_ray_r);
    for (int s = 1; s <= kFisheyeMonotoneSteps; ++s) {
      const double theta =
          max_theta *
          (static_cast<double>(s) / static_cast<double>(kFisheyeMonotoneSteps));
      const double t2 = theta * theta;
      const double t4 = t2 * t2;
      const double t6 = t4 * t2;
      const double t8 = t4 * t4;
      const double dtheta_d = 1.0 + 3.0 * cam.fisheye_k[0] * t2 +
                              5.0 * cam.fisheye_k[1] * t4 +
                              7.0 * cam.fisheye_k[2] * t6 +
                              9.0 * cam.fisheye_k[3] * t8;
      if (!std::isfinite(dtheta_d) || dtheta_d <= kMinDistortionJacobianDet) {
        if (err) *err = "Kannala-Brandt fisheye model folds inside FOV";
        return false;
      }
    }
  }
  return true;
}

std::string CurrentUtcIso8601() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  std::ostringstream oss;
  oss << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

std::string PixelFormatToConfigString(PixelFormat format) {
  return std::string(PixelFormatToString(format));
}

bool PixelFormatFromString(std::string_view s, PixelFormat* out) {
  if (!out) return false;
  if (s == "Gray8" || s == "gray8" || s == "GRAY8") {
    *out = PixelFormat::kGray8;
    return true;
  }
  if (s == "Rgb8" || s == "rgb8" || s == "RGB8") {
    *out = PixelFormat::kRgb8;
    return true;
  }
  if (s == "Bgr8" || s == "bgr8" || s == "BGR8") {
    *out = PixelFormat::kBgr8;
    return true;
  }
  if (s == "Yuyv" || s == "yuyv" || s == "YUYV") {
    *out = PixelFormat::kYuyv;
    return true;
  }
  if (s == "Bgra8" || s == "bgra8" || s == "BGRA8") {
    *out = PixelFormat::kBgra8;
    return true;
  }
  return false;
}

nlohmann::json CameraModelToJson(const gpu_apriltags::CameraModel& cam) {
  nlohmann::json j = {
      {"distortion_model", DistortionModelToString(cam.distortion_model)},
      {"width", cam.width},
      {"height", cam.height},
      {"fx", cam.fx},
      {"fy", cam.fy},
      {"cx", cam.cx},
      {"cy", cam.cy},
  };
  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    j["fisheye_k"] = {cam.fisheye_k[0], cam.fisheye_k[1], cam.fisheye_k[2],
                      cam.fisheye_k[3]};
    j["k1"] = cam.fisheye_k[0];
    j["k2"] = cam.fisheye_k[1];
    j["k3"] = cam.fisheye_k[2];
    j["k4"] = cam.fisheye_k[3];
  } else {
    j["k1"] = cam.k1;
    j["k2"] = cam.k2;
    j["p1"] = cam.p1;
    j["p2"] = cam.p2;
    j["k3"] = cam.k3;
    if (cam.k4 != 0.0 || cam.k5 != 0.0 || cam.k6 != 0.0) {
      j["k4"] = cam.k4;
      j["k5"] = cam.k5;
      j["k6"] = cam.k6;
    }
  }
  if (cam.readout_time_s > 0.0) {
    j["readout_time_s"] = cam.readout_time_s;
    j["readout_axis"] =
        (cam.readout_axis == gpu_apriltags::ReadoutAxis::Columns) ? "columns"
                                                                  : "rows";
  }
  return j;
}

bool CameraModelFromJson(const nlohmann::json& j,
                         gpu_apriltags::CameraModel* out, std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "camera_model must be a JSON object";
    return false;
  }

  gpu_apriltags::CameraModel cam;
  if (!j.contains("width") || !j["width"].is_number_integer() ||
      !j.contains("height") || !j["height"].is_number_integer()) {
    if (error) *error = "camera_model requires integer width and height";
    return false;
  }
  const int64_t raw_w = j["width"].get<int64_t>();
  const int64_t raw_h = j["height"].get<int64_t>();
  if (raw_w <= 0 || raw_h <= 0 || raw_w > kMaxImageDimensionPx ||
      raw_h > kMaxImageDimensionPx) {
    if (error) *error = "camera_model width/height out of valid range";
    return false;
  }
  cam.width = static_cast<int>(raw_w);
  cam.height = static_cast<int>(raw_h);

  if (!j.contains("fx") || !IsFiniteNumber(j["fx"], &cam.fx) ||
      !j.contains("fy") || !IsFiniteNumber(j["fy"], &cam.fy) ||
      !j.contains("cx") || !IsFiniteNumber(j["cx"], &cam.cx) ||
      !j.contains("cy") || !IsFiniteNumber(j["cy"], &cam.cy)) {
    if (error) *error = "camera_model requires finite fx, fy, cx, cy";
    return false;
  }
  if (cam.fx <= 0.0 || cam.fy <= 0.0) {
    if (error) *error = "camera_model fx and fy must be positive";
    return false;
  }

  std::string model_str = "pinhole";
  if (j.contains("distortion_model")) {
    if (!j["distortion_model"].is_string()) {
      if (error) *error = "camera_model.distortion_model must be a string";
      return false;
    }
    model_str = j["distortion_model"].get<std::string>();
  } else if (j.contains("model")) {
    if (!j["model"].is_string()) {
      if (error) *error = "camera_model.model must be a string";
      return false;
    }
    model_str = j["model"].get<std::string>();
  }
  if (!DistortionModelFromString(model_str, &cam.distortion_model)) {
    if (error) *error = "unknown distortion_model: " + model_str;
    return false;
  }

  auto read_opt_double = [&](const char* key, double& dst) -> bool {
    if (!j.contains(key)) return true;
    if (!IsFiniteNumber(j[key], &dst)) {
      if (error) {
        *error = std::string("camera_model.") + key + " must be a finite number";
      }
      return false;
    }
    return true;
  };

  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    if (j.contains("fisheye_k")) {
      if (!j["fisheye_k"].is_array() || j["fisheye_k"].size() != 4) {
        if (error) *error = "camera_model.fisheye_k must be a 4-element array";
        return false;
      }
      for (size_t i = 0; i < 4; ++i) {
        if (!IsFiniteNumber(j["fisheye_k"][i], &cam.fisheye_k[i])) {
          if (error) *error = "camera_model.fisheye_k contains non-finite value";
          return false;
        }
      }
    } else {
      if (!read_opt_double("k1", cam.fisheye_k[0]) ||
          !read_opt_double("k2", cam.fisheye_k[1]) ||
          !read_opt_double("k3", cam.fisheye_k[2]) ||
          !read_opt_double("k4", cam.fisheye_k[3])) {
        return false;
      }
    }
  } else if (cam.distortion_model ==
             gpu_apriltags::DistortionModel::BrownConrady) {
    if (!read_opt_double("k1", cam.k1) || !read_opt_double("k2", cam.k2) ||
        !read_opt_double("p1", cam.p1) || !read_opt_double("p2", cam.p2) ||
        !read_opt_double("k3", cam.k3) || !read_opt_double("k4", cam.k4) ||
        !read_opt_double("k5", cam.k5) || !read_opt_double("k6", cam.k6)) {
      return false;
    }
  } else {
    // Pinhole model: reject non-finite or non-zero distortion coefficients.
    for (const char* k : {"k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"}) {
      double v = 0.0;
      if (!read_opt_double(k, v)) return false;
      if (std::abs(v) > kZeroDistCoeffTol) {
        if (error) {
          *error =
              "pinhole camera_model cannot have non-zero distortion coefficient " +
              std::string(k);
        }
        return false;
      }
    }
    if (j.contains("fisheye_k")) {
      if (!j["fisheye_k"].is_array()) {
        if (error) *error = "camera_model.fisheye_k must be an array";
        return false;
      }
      for (size_t i = 0; i < j["fisheye_k"].size(); ++i) {
        double v = 0.0;
        if (!IsFiniteNumber(j["fisheye_k"][i], &v) ||
            std::abs(v) > kZeroDistCoeffTol) {
          if (error) {
            *error =
                "pinhole camera_model cannot have non-zero fisheye_k coefficients";
          }
          return false;
        }
      }
    }
  }

  if (!read_opt_double("readout_time_s", cam.readout_time_s)) return false;
  if (cam.readout_time_s < 0.0) {
    if (error) *error = "camera_model.readout_time_s must be non-negative";
    return false;
  }
  if (j.contains("readout_axis")) {
    if (!j["readout_axis"].is_string()) {
      if (error) *error = "camera_model.readout_axis must be a string";
      return false;
    }
    const std::string axis = j["readout_axis"].get<std::string>();
    if (axis == "rows") {
      cam.readout_axis = gpu_apriltags::ReadoutAxis::Rows;
    } else if (axis == "columns") {
      cam.readout_axis = gpu_apriltags::ReadoutAxis::Columns;
    } else {
      if (error) {
        *error = "camera_model.readout_axis must be 'rows' or 'columns'";
      }
      return false;
    }
  }

  *out = cam;
  return true;
}

nlohmann::json CameraModeToJson(const CameraMode& mode) {
  return {
      {"width", mode.width},
      {"height", mode.height},
      {"fps", mode.fps},
      {"format", PixelFormatToConfigString(mode.format)},
  };
}

bool CameraModeFromJson(const nlohmann::json& j, CameraMode* out,
                        std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "camera mode must be a JSON object";
    return false;
  }
  CameraMode m = *out;
  if (j.contains("width")) {
    if (!j["width"].is_number_integer() || j["width"].get<int64_t>() <= 0 ||
        j["width"].get<int64_t>() > kMaxImageDimensionPx) {
      if (error) *error = "camera mode width out of range";
      return false;
    }
    m.width = j["width"].get<uint32_t>();
  }
  if (j.contains("height")) {
    if (!j["height"].is_number_integer() || j["height"].get<int64_t>() <= 0 ||
        j["height"].get<int64_t>() > kMaxImageDimensionPx) {
      if (error) *error = "camera mode height out of range";
      return false;
    }
    m.height = j["height"].get<uint32_t>();
  }
  if (j.contains("fps")) {
    if (!IsFiniteNumber(j["fps"], &m.fps) || m.fps <= 0.0 ||
        m.fps > kMaxCameraModeFps) {
      if (error) *error = "camera mode fps must be in (0, 1000]";
      return false;
    }
  }
  if (j.contains("format")) {
    if (!j["format"].is_string() ||
        !PixelFormatFromString(j["format"].get<std::string>(), &m.format)) {
      if (error) *error = "invalid camera mode format";
      return false;
    }
  }
  *out = m;
  return true;
}

nlohmann::json CameraControlsToJson(const CameraControls& controls) {
  return {
      {"exposure_ms", controls.exposure_ms},
      {"gain", controls.gain},
      {"auto_exposure", controls.auto_exposure},
      {"auto_gain", controls.auto_gain},
      {"blur_capped_ae", controls.blur_capped_ae},
      {"max_auto_exposure_ms", controls.max_auto_exposure_ms},
  };
}

bool CameraControlsFromJson(const nlohmann::json& j, CameraControls* out,
                            std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "controls must be a JSON object";
    return false;
  }
  CameraControls c = *out;
  if (j.contains("exposure_ms")) {
    if (!IsFiniteNumber(j["exposure_ms"], &c.exposure_ms) ||
        c.exposure_ms < 0.0 || c.exposure_ms > kMaxControlExposureMs) {
      if (error) *error = "controls.exposure_ms must be in [0, 2000]";
      return false;
    }
  }
  if (j.contains("gain")) {
    if (!IsFiniteNumber(j["gain"], &c.gain) || c.gain < 0.0 ||
        c.gain > kMaxControlGain) {
      if (error) *error = "controls.gain must be in [0, 1000]";
      return false;
    }
  }
  if (j.contains("auto_exposure")) {
    if (!j["auto_exposure"].is_boolean()) {
      if (error) *error = "controls.auto_exposure must be boolean";
      return false;
    }
    c.auto_exposure = j["auto_exposure"].get<bool>();
  }
  if (j.contains("auto_gain")) {
    if (!j["auto_gain"].is_boolean()) {
      if (error) *error = "controls.auto_gain must be boolean";
      return false;
    }
    c.auto_gain = j["auto_gain"].get<bool>();
  }
  if (j.contains("blur_capped_ae")) {
    if (!j["blur_capped_ae"].is_boolean()) {
      if (error) *error = "controls.blur_capped_ae must be boolean";
      return false;
    }
    c.blur_capped_ae = j["blur_capped_ae"].get<bool>();
  }
  if (j.contains("max_auto_exposure_ms")) {
    if (!IsFiniteNumber(j["max_auto_exposure_ms"], &c.max_auto_exposure_ms) ||
        !IsValidBlurCappedMaxExposureMs(c.max_auto_exposure_ms)) {
      if (error) {
        *error = "controls.max_auto_exposure_ms must be in [0.2, 20.0]";
      }
      return false;
    }
  }
  if (c.blur_capped_ae) {
    // Enforce hardware manual mode and immediately cap exposure to the
    // motion-blur shutter ceiling so SetControls() never commands above it.
    c.auto_exposure = false;
    c.auto_gain = false;
    c.exposure_ms = std::clamp(c.exposure_ms, kMinBlurCappedMaxExposureMs,
                               c.max_auto_exposure_ms);
  }
  *out = c;
  return true;
}

nlohmann::json CameraExtrinsicsToJson(const CameraExtrinsics& ext) {
  return {
      {"x_m", ext.x_m},
      {"y_m", ext.y_m},
      {"z_m", ext.z_m},
      {"roll_rad", ext.roll_rad},
      {"pitch_rad", ext.pitch_rad},
      {"yaw_rad", ext.yaw_rad},
  };
}

std::optional<CameraExtrinsics> ParseOrMergeCameraExtrinsicsJson(
    const nlohmann::json& j, const std::optional<CameraExtrinsics>& base,
    std::string* error) {
  if (!j.is_object()) {
    if (error) *error = "extrinsics must be a JSON object";
    return std::nullopt;
  }
  const bool has_base = vision::HasValidExtrinsics(base);
  if (!has_base) {
    const bool has_x = j.contains("x_m");
    const bool has_y = j.contains("y_m");
    const bool has_z = j.contains("z_m");
    const bool has_roll = j.contains("roll_rad") || j.contains("roll_deg");
    const bool has_pitch = j.contains("pitch_rad") || j.contains("pitch_deg");
    const bool has_yaw = j.contains("yaw_rad") || j.contains("yaw_deg");
    if (!has_x || !has_y || !has_z || !has_roll || !has_pitch || !has_yaw) {
      if (error) {
        *error =
            "camera extrinsics are absent or invalid; all six fields "
            "(x_m, y_m, z_m, roll, pitch, yaw) are required";
      }
      return std::nullopt;
    }
  }
  CameraExtrinsics e = has_base ? *base : CameraExtrinsics{};
  auto read_bounded = [&](const char* k, double& v, double min_v,
                          double max_v) -> bool {
    if (!j.contains(k)) return true;
    double parsed = 0.0;
    if (!IsFiniteNumber(j[k], &parsed)) {
      if (error) {
        *error = std::string("extrinsics.") + k + " must be a finite number";
      }
      return false;
    }
    if (parsed < min_v || parsed > max_v) {
      if (error) {
        *error = std::string("extrinsics.") + k + " out of range";
      }
      return false;
    }
    v = parsed;
    return true;
  };
  auto read_angle = [&](const char* rad_k, const char* deg_k,
                        double& v) -> bool {
    double rad_val = v;
    double deg_val = 0.0;
    const bool has_rad = j.contains(rad_k);
    const bool has_deg = j.contains(deg_k);
    if (has_rad && !IsFiniteNumber(j[rad_k], &rad_val)) {
      if (error) {
        *error = std::string("extrinsics.") + rad_k + " must be a finite number";
      }
      return false;
    }
    if (has_deg && !IsFiniteNumber(j[deg_k], &deg_val)) {
      if (error) {
        *error = std::string("extrinsics.") + deg_k + " must be a finite number";
      }
      return false;
    }
    if (has_rad) {
      v = NormalizeAngleRad(rad_val);
    } else if (has_deg) {
      v = NormalizeAngleRad(deg_val * kDegToRad);
    }
    return true;
  };
  if (!read_bounded("x_m", e.x_m, -kMaxExtrinsicsTranslationM,
                    kMaxExtrinsicsTranslationM) ||
      !read_bounded("y_m", e.y_m, -kMaxExtrinsicsTranslationM,
                    kMaxExtrinsicsTranslationM) ||
      !read_bounded("z_m", e.z_m, -kMaxExtrinsicsTranslationM,
                    kMaxExtrinsicsTranslationM) ||
      !read_angle("roll_rad", "roll_deg", e.roll_rad) ||
      !read_angle("pitch_rad", "pitch_deg", e.pitch_rad) ||
      !read_angle("yaw_rad", "yaw_deg", e.yaw_rad)) {
    return std::nullopt;
  }
  if (!IsValidExtrinsics(e)) {
    if (error) *error = "extrinsics values are invalid";
    return std::nullopt;
  }
  return e;
}

bool CameraExtrinsicsFromJson(const nlohmann::json& j, CameraExtrinsics* out,
                              std::string* error) {
  if (!out) return false;
  auto parsed = ParseOrMergeCameraExtrinsicsJson(j, *out, error);
  if (!parsed.has_value()) return false;
  *out = *parsed;
  return true;
}

bool ApplyCameraExtrinsicsUpdate(const nlohmann::json& j,
                                 CameraConfigEntry* entry,
                                 std::string* error) {
  if (!entry) return false;
  auto parsed = ParseOrMergeCameraExtrinsicsJson(j, entry->extrinsics, error);
  if (!parsed.has_value()) {
    return false;
  }
  entry->extrinsics = *parsed;
  entry->raw_invalid_extrinsics.reset();
  entry->extrinsics_error.clear();
  return true;
}

nlohmann::json StreamSettings::ToJson() const {
  return {
      {"enabled", enabled},
      {"max_fps", max_fps},
      {"scale", scale},
      {"quality", quality},
  };
}

bool StreamSettingsFromJson(const nlohmann::json& j, StreamSettings* out,
                            std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "stream settings must be a JSON object";
    return false;
  }
  StreamSettings s = *out;
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "stream.enabled must be boolean";
      return false;
    }
    s.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("max_fps")) {
    if (!IsFiniteNumber(j["max_fps"], &s.max_fps) || s.max_fps <= 0.0 ||
        s.max_fps > kMaxStreamFps) {
      if (error) *error = "stream.max_fps must be in (0, 240]";
      return false;
    }
  }
  if (j.contains("scale")) {
    if (!IsFiniteNumber(j["scale"], &s.scale) ||
        s.scale <= kMinStreamScaleExclusive || s.scale > kMaxStreamScale) {
      if (error) *error = "stream.scale must be in (0.05, 1.0]";
      return false;
    }
  }
  if (j.contains("quality")) {
    if (!j["quality"].is_number_integer()) {
      if (error) *error = "stream.quality must be an integer";
      return false;
    }
    const int64_t q = j["quality"].get<int64_t>();
    if (q < kMinStreamQuality || q > kMaxStreamQuality) {
      if (error) *error = "stream.quality must be in [1, 100]";
      return false;
    }
    s.quality = static_cast<int>(q);
  }
  *out = s;
  return true;
}

bool HasEnabledAprilTagStage(
    const std::vector<PipelineStageSpec>& specs) noexcept {
  for (const auto& s : specs) {
    if (s.enabled && s.kind == "apriltag") return true;
  }
  return false;
}

bool HasAnyEnabledStage(
    const std::vector<PipelineStageSpec>& specs) noexcept {
  for (const auto& s : specs) {
    if (s.enabled) return true;
  }
  return false;
}

bool PipelineNeedsColorFrames(
    const std::vector<PipelineStageSpec>& specs) noexcept {
  for (const auto& s : specs) {
    if (!s.enabled) continue;
    if (s.kind == "ml_object" || s.kind == "ml_depth") return true;
    if (s.kind == "color") {
      // ColorBlobStage defaults to "hsv" unless explicitly set to "luma".
      if (s.config.is_object() && s.config.contains("color_space") &&
          s.config["color_space"].is_string() &&
          s.config["color_space"].get<std::string>() == "luma") {
        continue;
      }
      return true;
    }
  }
  return false;
}

DetectorSettings EffectiveAprilTagDetectorSettings(
    const DetectorSettings& base,
    const std::vector<PipelineStageSpec>& stages) {
  DetectorSettings effective = base;
  const PipelineStageSpec* active_apriltag = nullptr;
  for (const auto& s : stages) {
    if (s.enabled && s.kind == "apriltag") {
      active_apriltag = &s;
    }
  }
  if (active_apriltag && active_apriltag->config.is_object() &&
      !active_apriltag->config.empty()) {
    const nlohmann::json& patch =
        (active_apriltag->config.contains("detector") &&
         active_apriltag->config["detector"].is_object())
            ? active_apriltag->config["detector"]
            : active_apriltag->config;
    try {
      effective.ApplyJsonPatch(patch);
    } catch (...) {
      return base;
    }
  }
  return effective;
}

DetectorSettings EffectiveAprilTagDetectorSettings(
    const CameraConfigEntry& entry) {
  return EffectiveAprilTagDetectorSettings(entry.detector,
                                           entry.pipeline_stages);
}

bool PipelineStageSpecFromJson(const nlohmann::json& j, PipelineStageSpec* out,
                               std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "pipeline stage spec must be a JSON object";
    return false;
  }
  PipelineStageSpec spec;
  if (!j.contains("kind") || !j["kind"].is_string() ||
      j["kind"].get<std::string>().empty()) {
    if (error) *error = "pipeline stage kind must be a non-empty string";
    return false;
  }
  spec.kind = j["kind"].get<std::string>();
  if (!IsRegisteredPipelineStageKind(spec.kind)) {
    if (error) *error = "unknown pipeline stage kind: " + spec.kind;
    return false;
  }
  if (j.contains("id")) {
    if (!j["id"].is_string() || j["id"].get<std::string>().empty()) {
      if (error) *error = "pipeline stage id must be a non-empty string";
      return false;
    }
    spec.id = j["id"].get<std::string>();
  } else {
    spec.id = spec.kind;
  }
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "pipeline stage enabled must be boolean";
      return false;
    }
    spec.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("execution_mode")) {
    if (!j["execution_mode"].is_string()) {
      if (error) *error = "pipeline stage execution_mode must be a string";
      return false;
    }
    const std::string mode = j["execution_mode"].get<std::string>();
    if (!IsValidStageExecutionMode(mode)) {
      if (error) {
        *error = "pipeline stage execution_mode must be 'sync' or 'async'";
      }
      return false;
    }
    spec.execution_mode = mode;
  }
  if (j.contains("max_result_age_ms")) {
    double age_ms = 0.0;
    if (!IsFiniteNumber(j["max_result_age_ms"], &age_ms) ||
        !IsValidStageMaxResultAgeMs(age_ms)) {
      if (error) {
        *error = "pipeline stage max_result_age_ms must be in [" +
                 std::to_string(static_cast<int>(kMinStageMaxResultAgeMs)) +
                 ", " +
                 std::to_string(static_cast<int>(kMaxStageMaxResultAgeMs)) +
                 "]";
      }
      return false;
    }
    spec.max_result_age_ms = age_ms;
  }
  if (j.contains("target_fps")) {
    double target_fps = 0.0;
    if (!IsFiniteNumber(j["target_fps"], &target_fps) ||
        !IsValidStageTargetFps(target_fps)) {
      if (error) {
        *error = "pipeline stage target_fps must be in [" +
                 std::to_string(static_cast<int>(kMinStageTargetFps)) + ", " +
                 std::to_string(static_cast<int>(kMaxStageTargetFps)) + "]";
      }
      return false;
    }
    spec.target_fps = target_fps;
  }
  if (j.contains("config")) {
    if (!j["config"].is_object()) {
      if (error) *error = "pipeline stage config must be a JSON object";
      return false;
    }
    spec.config = j["config"];
  }
  *out = std::move(spec);
  return true;
}

nlohmann::json CalibrationRecord::ToJson() const {
  nlohmann::json j = CameraModelToJson(camera_model);
  j["camera_model"] = CameraModelToJson(camera_model);
  j["reproj_error_px"] = reproj_error_px;
  j["held_out_reproj_error_px"] = held_out_reproj_error_px;
  j["max_corner_uncertainty_px"] = max_corner_uncertainty_px;
  j["fx_uncertainty_px"] = fx_uncertainty_px;
  j["fy_uncertainty_px"] = fy_uncertainty_px;
  j["cx_uncertainty_px"] = cx_uncertainty_px;
  j["cy_uncertainty_px"] = cy_uncertainty_px;
  j["quality_label"] = quality_label;
  j["timestamp_iso"] = timestamp_iso;
  j["sample_count"] = sample_count;
  j["imported"] = imported;
  return j;
}

bool ParseCalibrationRecordJson(const nlohmann::json& j, CalibrationRecord* out,
                                bool allow_normalize_unknown_rms_label,
                                std::string* normalized_from_label,
                                std::string* error) {
  if (normalized_from_label) normalized_from_label->clear();
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "calibration record must be a JSON object";
    return false;
  }
  CalibrationRecord rec;
  const nlohmann::json& model_json =
      (j.contains("camera_model") && j["camera_model"].is_object())
          ? j["camera_model"]
          : j;
  if (!CameraModelFromJson(model_json, &rec.camera_model, error)) {
    return false;
  }
  if (!ValidateNonFoldingCameraModel(rec.camera_model, {}, error)) {
    return false;
  }
  if (j.contains("imported")) {
    if (!j["imported"].is_boolean()) {
      if (error) *error = "calibration.imported must be a boolean";
      return false;
    }
    rec.imported = j["imported"].get<bool>();
  }

  bool has_quality_label = false;
  std::string raw_quality_label;
  if (j.contains("quality_label")) {
    if (!j["quality_label"].is_string()) {
      if (error) *error = "calibration.quality_label must be a string";
      return false;
    }
    raw_quality_label = j["quality_label"].get<std::string>();
    if (raw_quality_label != "Good" && raw_quality_label != "Fair" &&
        raw_quality_label != "Poor" && raw_quality_label != "Unknown" &&
        raw_quality_label != "Uncalibrated") {
      if (error) {
        *error =
            "calibration.quality_label must be Good, Fair, Poor, Unknown, or Uncalibrated";
      }
      return false;
    }
    has_quality_label = true;
  }

  if (j.contains("reproj_error_px")) {
    if (!IsFiniteNumber(j["reproj_error_px"], &rec.reproj_error_px)) {
      if (error) *error = "calibration.reproj_error_px must be a finite number";
      return false;
    }
    if (rec.reproj_error_px < 0.0) {
      const bool is_unknown_sentinel =
          (rec.reproj_error_px == kUnknownReprojErrorPx);
      const bool label_missing_or_unknown =
          !has_quality_label || raw_quality_label == "Unknown";
      const bool can_normalize_optimistic_label =
          allow_normalize_unknown_rms_label &&
          (raw_quality_label == "Good" || raw_quality_label == "Fair");
      if (!is_unknown_sentinel ||
          (!label_missing_or_unknown && !can_normalize_optimistic_label)) {
        if (error) *error = "calibration.reproj_error_px must be non-negative";
        return false;
      }
      if (can_normalize_optimistic_label && normalized_from_label) {
        *normalized_from_label = raw_quality_label;
      }
    }
  }
  // When reproj_error_px is omitted, CalibrationRecord defaults to -1.0 (Unknown).
  if (j.contains("held_out_reproj_error_px")) {
    if (!IsFiniteNumber(j["held_out_reproj_error_px"],
                        &rec.held_out_reproj_error_px)) {
      if (error) {
        *error = "calibration.held_out_reproj_error_px must be a finite number";
      }
      return false;
    }
    if (rec.held_out_reproj_error_px < 0.0 &&
        rec.held_out_reproj_error_px != kUnknownReprojErrorPx) {
      if (error) {
        *error =
            "calibration.held_out_reproj_error_px must be non-negative or -1.0";
      }
      return false;
    }
  }
  auto read_nonneg_unc = [&](const char* key, double& dst) -> bool {
    if (!j.contains(key)) return true;
    if (!IsFiniteNumber(j[key], &dst) || dst < 0.0) {
      if (error) {
        *error = std::string("calibration.") + key + " must be non-negative";
      }
      return false;
    }
    return true;
  };
  if (!read_nonneg_unc("max_corner_uncertainty_px",
                       rec.max_corner_uncertainty_px) ||
      !read_nonneg_unc("fx_uncertainty_px", rec.fx_uncertainty_px) ||
      !read_nonneg_unc("fy_uncertainty_px", rec.fy_uncertainty_px) ||
      !read_nonneg_unc("cx_uncertainty_px", rec.cx_uncertainty_px) ||
      !read_nonneg_unc("cy_uncertainty_px", rec.cy_uncertainty_px)) {
    return false;
  }
  if (has_quality_label) {
    rec.quality_label = raw_quality_label;
    // Missing or unknown-sentinel RMS cannot claim Good or Fair quality.
    if (rec.reproj_error_px < 0.0 && rec.quality_label != "Poor" &&
        rec.quality_label != "Uncalibrated") {
      rec.quality_label = "Unknown";
    }
  } else {
    rec.quality_label = QualityLabelFromReprojError(rec.reproj_error_px);
  }
  if (j.contains("timestamp_iso")) {
    if (!j["timestamp_iso"].is_string()) {
      if (error) *error = "calibration.timestamp_iso must be a string";
      return false;
    }
    rec.timestamp_iso = j["timestamp_iso"].get<std::string>();
  }
  if (j.contains("sample_count")) {
    if (!j["sample_count"].is_number_unsigned() &&
        !j["sample_count"].is_number_integer()) {
      if (error) *error = "calibration.sample_count must be an integer";
      return false;
    }
    uint64_t sc = 0;
    if (j["sample_count"].is_number_unsigned()) {
      sc = j["sample_count"].get<uint64_t>();
    } else {
      const int64_t signed_sc = j["sample_count"].get<int64_t>();
      if (signed_sc < 0) {
        if (error) *error = "calibration.sample_count must be non-negative";
        return false;
      }
      sc = static_cast<uint64_t>(signed_sc);
    }
    if (sc > std::numeric_limits<uint32_t>::max()) {
      if (error) *error = "calibration.sample_count exceeds uint32 maximum";
      return false;
    }
    rec.sample_count = static_cast<uint32_t>(sc);
  }
  *out = rec;
  return true;
}

bool CalibrationRecordFromJson(const nlohmann::json& j, CalibrationRecord* out,
                               std::string* error) {
  return ParseCalibrationRecordJson(
      j, out, /*allow_normalize_unknown_rms_label=*/false, nullptr, error);
}

nlohmann::json ExportOpenCvCalibrationJson(const CalibrationRecord& rec) {
  const auto& cam = rec.camera_model;
  const std::vector<double> dist = DistCoeffsVectorForModel(cam);
  return {
      {"image_width", cam.width},
      {"image_height", cam.height},
      {"camera_matrix",
       {{"rows", 3},
        {"cols", 3},
        {"data",
         {cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0}}}},
      {"dist_coeffs",
       {{"rows", 1},
        {"cols", static_cast<int>(dist.size())},
        {"data", dist}}},
      {"distortion_model", DistortionModelToString(cam.distortion_model)},
  };
}

bool ImportOpenCvCalibrationJson(const nlohmann::json& j,
                                 CalibrationRecord* out, std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "OpenCV calibration JSON must be an object";
    return false;
  }
  if (!j.contains("image_width") || !j["image_width"].is_number_integer() ||
      !j.contains("image_height") || !j["image_height"].is_number_integer()) {
    if (error) {
      *error = "OpenCV calibration requires integer image_width and image_height";
    }
    return false;
  }
  const int64_t w = j["image_width"].get<int64_t>();
  const int64_t h = j["image_height"].get<int64_t>();
  if (w <= 0 || h <= 0 || w > kMaxImageDimensionPx ||
      h > kMaxImageDimensionPx) {
    if (error) *error = "OpenCV calibration dimensions out of valid range";
    return false;
  }
  if (!j.contains("camera_matrix")) {
    if (error) *error = "OpenCV calibration missing camera_matrix";
    return false;
  }
  gpu_apriltags::CameraModel cam;
  cam.width = static_cast<int>(w);
  cam.height = static_cast<int>(h);
  if (!ParseCameraMatrix3x3(j["camera_matrix"], cam.fx, cam.fy, cam.cx, cam.cy,
                            error, "camera_matrix")) {
    return false;
  }
  if (!j.contains("dist_coeffs")) {
    if (error) *error = "OpenCV calibration missing dist_coeffs";
    return false;
  }
  std::vector<double> coeffs;
  if (!ParseDistCoeffsVector(j["dist_coeffs"], coeffs, error, "dist_coeffs")) {
    return false;
  }

  gpu_apriltags::DistortionModel model =
      gpu_apriltags::DistortionModel::BrownConrady;
  if (j.contains("distortion_model")) {
    if (!j["distortion_model"].is_string() ||
        !DistortionModelFromString(j["distortion_model"].get<std::string>(),
                                   &model)) {
      if (error) *error = "OpenCV calibration unknown distortion_model";
      return false;
    }
  }
  if (!ApplyDistCoeffsToModel(model, coeffs, cam, error)) {
    return false;
  }
  if (!ValidateNonFoldingCameraModel(cam, {}, error)) {
    return false;
  }

  CalibrationRecord rec;
  rec.camera_model = cam;
  rec.imported = true;
  if (j.contains("reproj_error_px")) {
    if (!IsFiniteNumber(j["reproj_error_px"], &rec.reproj_error_px) ||
        rec.reproj_error_px < 0.0) {
      if (error) *error = "OpenCV calibration reproj_error_px must be non-negative";
      return false;
    }
    rec.quality_label = QualityLabelFromReprojError(rec.reproj_error_px);
    if (IsPoorCalibrationQuality(rec)) {
      if (error) {
        *error = "OpenCV calibration quality is Poor (reproj_error_px=" +
                 std::to_string(rec.reproj_error_px) + " >= " +
                 std::to_string(kPoorCalibrationRmsThresholdPx) +
                 " px); refusing to import poor calibration";
      }
      return false;
    }
  } else {
    rec.reproj_error_px = kUnknownReprojErrorPx;
    rec.quality_label = "Unknown";
  }
  rec.timestamp_iso = CurrentUtcIso8601();
  *out = std::move(rec);
  return true;
}

nlohmann::json ExportPhotonVisionCalibrationJson(const CalibrationRecord& rec) {
  const auto& cam = rec.camera_model;
  const std::vector<double> dist = DistCoeffsVectorForModel(cam);
  const char* lens_model =
      (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt)
          ? "LENSMODEL_OPENCV_FISHEYE"
          : "LENSMODEL_OPENCV";
  nlohmann::json out = {
      {"resolution", {{"width", cam.width}, {"height", cam.height}}},
      {"cameraIntrinsics",
       {{"rows", 3},
        {"cols", 3},
        {"type", kOpenCvCv64FType},
        {"data",
         {cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0}}}},
      {"distCoeffs",
       {{"rows", 1},
        {"cols", static_cast<int>(dist.size())},
        {"type", kOpenCvCv64FType},
        {"data", dist}}},
      {"lensModel", lens_model},
  };
  if (std::isfinite(rec.reproj_error_px) && rec.reproj_error_px >= 0.0) {
    out["calRMSE"] = rec.reproj_error_px;
  }
  return out;
}

bool ImportPhotonVisionCalibrationJson(const nlohmann::json& j,
                                       CalibrationRecord* out,
                                       std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "PhotonVision calibration JSON must be an object";
    return false;
  }
  if (!j.contains("resolution") || !j["resolution"].is_object()) {
    if (error) *error = "PhotonVision calibration missing resolution object";
    return false;
  }
  const auto& res = j["resolution"];
  if (!res.contains("width") || !res["width"].is_number_integer() ||
      !res.contains("height") || !res["height"].is_number_integer()) {
    if (error) {
      *error = "PhotonVision resolution requires integer width and height";
    }
    return false;
  }
  const int64_t w = res["width"].get<int64_t>();
  const int64_t h = res["height"].get<int64_t>();
  if (w <= 0 || h <= 0 || w > kMaxImageDimensionPx ||
      h > kMaxImageDimensionPx) {
    if (error) *error = "PhotonVision resolution dimensions out of valid range";
    return false;
  }
  if (!j.contains("cameraIntrinsics")) {
    if (error) *error = "PhotonVision calibration missing cameraIntrinsics";
    return false;
  }
  gpu_apriltags::CameraModel cam;
  cam.width = static_cast<int>(w);
  cam.height = static_cast<int>(h);
  if (!ParseCameraMatrix3x3(j["cameraIntrinsics"], cam.fx, cam.fy, cam.cx,
                            cam.cy, error, "cameraIntrinsics")) {
    return false;
  }
  if (!j.contains("distCoeffs")) {
    if (error) *error = "PhotonVision calibration missing distCoeffs";
    return false;
  }
  std::vector<double> coeffs;
  if (!ParseDistCoeffsVector(j["distCoeffs"], coeffs, error, "distCoeffs")) {
    return false;
  }

  gpu_apriltags::DistortionModel model =
      gpu_apriltags::DistortionModel::BrownConrady;
  if (j.contains("lensModel")) {
    if (!j["lensModel"].is_string()) {
      if (error) *error = "PhotonVision lensModel must be a string";
      return false;
    }
    const std::string lm = ToLowerAscii(j["lensModel"].get<std::string>());
    if (lm == "lensmodel_opencv_fisheye" || lm == "opencv_fisheye" ||
        lm == "fisheye" || lm == "kannala_brandt" || lm == "equidistant") {
      model = gpu_apriltags::DistortionModel::KannalaBrandt;
    } else if (lm == "lensmodel_opencv" || lm == "opencv" ||
               lm == "brown_conrady" || lm == "plumb_bob") {
      model = gpu_apriltags::DistortionModel::BrownConrady;
    } else if (lm == "pinhole" || lm == "none") {
      model = gpu_apriltags::DistortionModel::None;
    } else {
      if (error) {
        *error = "PhotonVision unknown lensModel: " +
                 j["lensModel"].get<std::string>();
      }
      return false;
    }
  }
  if (!ApplyDistCoeffsToModel(model, coeffs, cam, error)) {
    return false;
  }
  if (!ValidateNonFoldingCameraModel(cam, {}, error)) {
    return false;
  }

  CalibrationRecord rec;
  rec.camera_model = cam;
  rec.imported = true;
  if (j.contains("calRMSE")) {
    if (!IsFiniteNumber(j["calRMSE"], &rec.reproj_error_px) ||
        rec.reproj_error_px < 0.0) {
      if (error) *error = "PhotonVision calRMSE must be non-negative";
      return false;
    }
    rec.quality_label = QualityLabelFromReprojError(rec.reproj_error_px);
    if (IsPoorCalibrationQuality(rec)) {
      if (error) {
        *error = "PhotonVision calibration quality is Poor (calRMSE=" +
                 std::to_string(rec.reproj_error_px) + " >= " +
                 std::to_string(kPoorCalibrationRmsThresholdPx) +
                 " px); refusing to import poor calibration";
      }
      return false;
    }
  } else {
    rec.reproj_error_px = kUnknownReprojErrorPx;
    rec.quality_label = "Unknown";
  }
  rec.timestamp_iso = CurrentUtcIso8601();
  *out = std::move(rec);
  return true;
}

std::string CameraConfigEntry::ResolutionKey(uint32_t width, uint32_t height) {
  return std::to_string(width) + "x" + std::to_string(height);
}

const CalibrationRecord* CameraConfigEntry::FindCalibration(
    uint32_t width, uint32_t height) const noexcept {
  const auto it = calibrations.find(ResolutionKey(width, height));
  if (it == calibrations.end()) return nullptr;
  return &it->second;
}

const CalibrationRecord* CameraConfigEntry::FindUsableCalibration(
    uint32_t width, uint32_t height) const noexcept {
  const CalibrationRecord* cal = FindCalibration(width, height);
  if (!cal || IsPoorCalibrationQuality(*cal)) return nullptr;
  return cal;
}

nlohmann::json CameraConfigEntry::ToJson() const {
  nlohmann::json cals = nlohmann::json::object();
  for (const auto& [res_key, rec] : calibrations) {
    cals[res_key] = rec.ToJson();
  }
  nlohmann::json stages = nlohmann::json::array();
  if (!pipeline_stages_valid && raw_invalid_pipeline_stages.has_value()) {
    stages = *raw_invalid_pipeline_stages;
  } else {
    for (const auto& s : pipeline_stages) {
      stages.push_back(s.ToJson());
    }
  }
  const bool ext_valid = HasValidExtrinsics();
  return {
      {"stable_key", stable_key},
      {"name", name},
      {"usb_port", usb_port},
      {"hardware_id", hardware_id},
      {"enabled", enabled},
      {"requested_mode", CameraModeToJson(requested_mode)},
      {"controls", CameraControlsToJson(controls)},
      {"detector", detector.ToJson()},
      {"pipeline_stages", std::move(stages)},
      {"stream", stream.ToJson()},
      {"extrinsics", ext_valid
                         ? CameraExtrinsicsToJson(*extrinsics)
                         : (raw_invalid_extrinsics.has_value()
                                ? *raw_invalid_extrinsics
                                : nlohmann::json(nullptr))},
      {"extrinsics_valid", ext_valid},
      {"latency_offset_ms", latency_offset_ms},
      {"calibrations", std::move(cals)},
  };
}

bool CameraConfigEntryFromJson(const nlohmann::json& j, CameraConfigEntry* out,
                               std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "camera config entry must be a JSON object";
    return false;
  }
  CameraConfigEntry e;
  e.extrinsics = std::nullopt;
  if (j.contains("stable_key")) {
    if (!j["stable_key"].is_string()) {
      if (error) *error = "camera.stable_key must be a string";
      return false;
    }
    e.stable_key = j["stable_key"].get<std::string>();
  }
  if (j.contains("name")) {
    if (!j["name"].is_string() || j["name"].get<std::string>().empty()) {
      if (error) *error = "camera.name must be a non-empty string";
      return false;
    }
    e.name = j["name"].get<std::string>();
  }
  if (j.contains("usb_port")) {
    if (!j["usb_port"].is_string()) {
      if (error) *error = "camera.usb_port must be a string";
      return false;
    }
    e.usb_port = j["usb_port"].get<std::string>();
  }
  if (j.contains("hardware_id")) {
    if (!j["hardware_id"].is_string()) {
      if (error) *error = "camera.hardware_id must be a string";
      return false;
    }
    e.hardware_id = j["hardware_id"].get<std::string>();
  }
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "camera.enabled must be boolean";
      return false;
    }
    e.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("requested_mode")) {
    if (!CameraModeFromJson(j["requested_mode"], &e.requested_mode, error)) {
      return false;
    }
  }
  if (j.contains("controls")) {
    if (!CameraControlsFromJson(j["controls"], &e.controls, error)) {
      return false;
    }
  }
  if (j.contains("detector")) {
    if (!j["detector"].is_object()) {
      if (error) *error = "camera.detector must be a JSON object";
      return false;
    }
    try {
      e.detector.ApplyJsonPatch(j["detector"]);
    } catch (const std::exception& ex) {
      if (error) *error = std::string("invalid camera.detector: ") + ex.what();
      return false;
    }
  }
  if (j.contains("pipeline_stages")) {
    if (!j["pipeline_stages"].is_array()) {
      if (error) *error = "camera.pipeline_stages must be a JSON array";
      return false;
    }
    if (j["pipeline_stages"].size() > kMaxPipelineStages) {
      if (error) {
        *error = "camera.pipeline_stages exceeds maximum of " +
                 std::to_string(kMaxPipelineStages) + " stages";
      }
      return false;
    }
    e.pipeline_stages.clear();
    std::unordered_set<std::string> seen_stage_ids;
    for (size_t i = 0; i < j["pipeline_stages"].size(); ++i) {
      PipelineStageSpec spec;
      std::string stage_err;
      if (!PipelineStageSpecFromJson(j["pipeline_stages"][i], &spec,
                                     &stage_err)) {
        if (error) {
          *error = "camera.pipeline_stages[" + std::to_string(i) +
                   "]: " + stage_err;
        }
        return false;
      }
      if (!seen_stage_ids.insert(spec.id).second) {
        if (error) {
          *error = "camera.pipeline_stages[" + std::to_string(i) +
                   "]: duplicate pipeline stage id '" + spec.id + "'";
        }
        return false;
      }
      e.pipeline_stages.push_back(std::move(spec));
    }
    if (!HasAnyEnabledStage(e.pipeline_stages)) {
      if (error) {
        *error =
            "camera.pipeline_stages must include at least one enabled stage";
      }
      return false;
    }
  }
  if (j.contains("stream")) {
    if (!StreamSettingsFromJson(j["stream"], &e.stream, error)) {
      return false;
    }
  }
  bool legacy_ext_valid = true;
  if (j.contains("extrinsics_valid")) {
    if (!j["extrinsics_valid"].is_boolean()) {
      if (error) *error = "camera.extrinsics_valid must be boolean";
      return false;
    }
    legacy_ext_valid = j["extrinsics_valid"].get<bool>();
  }
  if (j.contains("extrinsics")) {
    if (j["extrinsics"].is_null()) {
      if (j.contains("extrinsics_valid") && legacy_ext_valid) {
        if (error) {
          *error =
              "camera.extrinsics_valid cannot be true when extrinsics is null";
        }
        return false;
      }
      e.extrinsics = std::nullopt;
      e.raw_invalid_extrinsics.reset();
      e.extrinsics_error = "mount extrinsics absent";
    } else if (j.contains("extrinsics_valid") && !legacy_ext_valid) {
      e.extrinsics = std::nullopt;
      e.raw_invalid_extrinsics = j["extrinsics"];
      e.extrinsics_error = "extrinsics_valid is false";
    } else {
      auto parsed = ParseOrMergeCameraExtrinsicsJson(j["extrinsics"],
                                                    /*base=*/std::nullopt,
                                                    error);
      if (!parsed.has_value()) {
        return false;
      }
      e.extrinsics = *parsed;
      e.raw_invalid_extrinsics.reset();
      e.extrinsics_error.clear();
    }
  } else {
    if (j.contains("extrinsics_valid") && legacy_ext_valid) {
      if (error) {
        *error =
            "camera.extrinsics_valid cannot be true when extrinsics are omitted";
      }
      return false;
    }
    e.extrinsics = std::nullopt;
    e.raw_invalid_extrinsics.reset();
    e.extrinsics_error =
        legacy_ext_valid ? "extrinsics missing" : "extrinsics_valid is false";
  }
  if (j.contains("latency_offset_ms")) {
    double lat = 0.0;
    if (!IsFiniteNumber(j["latency_offset_ms"], &lat)) {
      if (error) *error = "camera.latency_offset_ms must be a finite number";
      return false;
    }
    if (lat < -kMaxLatencyOffsetMs || lat > kMaxLatencyOffsetMs) {
      if (error) *error = "camera.latency_offset_ms must be in [-500, 500]";
      return false;
    }
    e.latency_offset_ms = lat;
  }
  if (j.contains("calibrations")) {
    if (!j["calibrations"].is_object()) {
      if (error) *error = "camera.calibrations must be a JSON object";
      return false;
    }
    for (auto it = j["calibrations"].begin(); it != j["calibrations"].end();
         ++it) {
      CalibrationRecord rec;
      std::string cal_err;
      if (!CalibrationRecordFromJson(it.value(), &rec, &cal_err)) {
        if (error) {
          *error = "camera.calibrations[" + it.key() + "]: " + cal_err;
        }
        return false;
      }
      const std::string expected_key = CameraConfigEntry::ResolutionKey(
          static_cast<uint32_t>(rec.camera_model.width),
          static_cast<uint32_t>(rec.camera_model.height));
      if (it.key() != expected_key) {
        if (error) {
          *error = "calibration key '" + it.key() +
                   "' does not match camera_model resolution '" + expected_key +
                   "'";
        }
        return false;
      }
      e.calibrations[it.key()] = std::move(rec);
    }
  }
  *out = std::move(e);
  return true;
}

bool IsValidNt4ServerHost(std::string_view host) noexcept {
  for (unsigned char c : host) {
    if (c <= kMinPrintableAscii || c == kAsciiDel || c == '/' || c == '?' ||
        c == '#') {
      return false;
    }
  }
  return true;
}

bool IsValidNt4TablePrefix(std::string_view prefix) noexcept {
  if (prefix.size() < kMinNonEmptyNt4TopicLen || prefix.front() != '/' ||
      prefix.back() == '/') {
    return false;
  }
  if (prefix.find("//") != std::string_view::npos) return false;
  for (unsigned char c : prefix) {
    if (c <= kMinPrintableAscii || c == kAsciiDel) return false;
  }
  return true;
}

bool IsValidNt4TopicPath(std::string_view topic) noexcept {
  if (topic.empty()) return true;  // Empty clears override and uses default topic
  if (topic.size() < kMinNonEmptyNt4TopicLen || topic.front() != '/' ||
      topic.back() == '/') {
    return false;
  }
  if (topic.find("//") != std::string_view::npos) return false;
  for (unsigned char c : topic) {
    if (c < kMinPrintableAscii || c == kAsciiDel) return false;
  }
  return true;
}

nlohmann::json Nt4Settings::ToJson() const {
  return {
      {"enabled", enabled},
      {"server_host", server_host},
      {"server_port", server_port},
      {"team_number", team_number},
      {"client_name", client_name},
      {"table_prefix", table_prefix},
      {"reconnect_interval_ms", reconnect_interval_ms},
      {"rtt_sync_interval_ms", rtt_sync_interval_ms},
      {"publish_detections_json", publish_detections_json},
      {"use_imu_prior", use_imu_prior},
      {"gyro_rotation2d_topic", gyro_rotation2d_topic},
  };
}

bool Nt4SettingsFromJson(const nlohmann::json& j, Nt4Settings* out,
                         std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "nt4 must be a JSON object";
    return false;
  }
  Nt4Settings n = *out;
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "nt4.enabled must be boolean";
      return false;
    }
    n.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("server_host")) {
    if (!j["server_host"].is_string()) {
      if (error) *error = "nt4.server_host must be a string";
      return false;
    }
    const std::string host = j["server_host"].get<std::string>();
    if (!IsValidNt4ServerHost(host)) {
      if (error) {
        *error =
            "nt4.server_host must not contain whitespace or control characters";
      }
      return false;
    }
    n.server_host = host;
  }
  if (j.contains("server_port")) {
    if (!j["server_port"].is_number_integer()) {
      if (error) *error = "nt4.server_port must be an integer";
      return false;
    }
    const int64_t p = j["server_port"].get<int64_t>();
    if (p < kMinTcpPort || p > kMaxTcpPort) {
      if (error) *error = "nt4.server_port must be in [1, 65535]";
      return false;
    }
    n.server_port = static_cast<uint16_t>(p);
  }
  if (j.contains("team_number")) {
    if (!j["team_number"].is_number_integer()) {
      if (error) *error = "nt4.team_number must be an integer";
      return false;
    }
    const int64_t t = j["team_number"].get<int64_t>();
    if (t < 0 || t > kMaxConfigFrcTeamNumber) {
      if (error) {
        *error = "nt4.team_number must be in [0, " +
                 std::to_string(kMaxConfigFrcTeamNumber) + "]";
      }
      return false;
    }
    n.team_number = static_cast<int>(t);
  }
  if (j.contains("client_name")) {
    if (!j["client_name"].is_string()) {
      if (error) *error = "nt4.client_name must be a string";
      return false;
    }
    n.client_name = j["client_name"].get<std::string>();
  }
  if (j.contains("table_prefix")) {
    if (!j["table_prefix"].is_string()) {
      if (error) *error = "nt4.table_prefix must be a string";
      return false;
    }
    const std::string prefix = j["table_prefix"].get<std::string>();
    if (!IsValidNt4TablePrefix(prefix)) {
      if (error) {
        *error =
            "nt4.table_prefix must start with '/', have no trailing '/' or '//' "
            "and contain no whitespace or control characters";
      }
      return false;
    }
    n.table_prefix = prefix;
  }
  if (j.contains("reconnect_interval_ms")) {
    if (!j["reconnect_interval_ms"].is_number_integer()) {
      if (error) *error = "nt4.reconnect_interval_ms must be an integer";
      return false;
    }
    const int64_t v = j["reconnect_interval_ms"].get<int64_t>();
    if (v < kMinNt4ReconnectIntervalMs || v > kMaxNt4ReconnectIntervalMs) {
      if (error) {
        *error = "nt4.reconnect_interval_ms must be in [50, 600000]";
      }
      return false;
    }
    n.reconnect_interval_ms = static_cast<int>(v);
  }
  if (j.contains("rtt_sync_interval_ms")) {
    if (!j["rtt_sync_interval_ms"].is_number_integer()) {
      if (error) *error = "nt4.rtt_sync_interval_ms must be an integer";
      return false;
    }
    const int64_t v = j["rtt_sync_interval_ms"].get<int64_t>();
    if (v < kMinNt4RttSyncIntervalMs || v > kMaxNt4RttSyncIntervalMs) {
      if (error) {
        *error = "nt4.rtt_sync_interval_ms must be in [100, 600000]";
      }
      return false;
    }
    n.rtt_sync_interval_ms = static_cast<int>(v);
  }
  if (j.contains("publish_detections_json")) {
    if (!j["publish_detections_json"].is_boolean()) {
      if (error) *error = "nt4.publish_detections_json must be boolean";
      return false;
    }
    n.publish_detections_json = j["publish_detections_json"].get<bool>();
  }
  if (j.contains("use_imu_prior")) {
    if (!j["use_imu_prior"].is_boolean()) {
      if (error) *error = "nt4.use_imu_prior must be boolean";
      return false;
    }
    n.use_imu_prior = j["use_imu_prior"].get<bool>();
  }
  if (j.contains("gyro_rotation2d_topic")) {
    if (!j["gyro_rotation2d_topic"].is_string()) {
      if (error) *error = "nt4.gyro_rotation2d_topic must be a string";
      return false;
    }
    const auto topic = j["gyro_rotation2d_topic"].get<std::string>();
    if (!IsValidNt4TopicPath(topic)) {
      if (error) {
        *error =
            "nt4.gyro_rotation2d_topic must be empty or a valid '/' topic path";
      }
      return false;
    }
    n.gyro_rotation2d_topic = topic;
  }
  *out = std::move(n);
  return true;
}

nlohmann::json MatchRecordingSettings::ToJson() const {
  return {
      {"trigger_mode", trigger_mode},
      {"target_fps", target_fps},
      {"bitrate_kbps", bitrate_kbps},
      {"max_dimension_px", max_dimension_px},
      {"stop_grace_s", stop_grace_s},
      {"max_duration_s", max_duration_s},
      {"fragment_interval_s", fragment_interval_s},
      {"max_disk_bytes", max_disk_bytes},
      {"record_telemetry", record_telemetry},
  };
}

bool MatchRecordingSettingsFromJson(const nlohmann::json& j,
                                    MatchRecordingSettings* out,
                                    std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "match_recording must be a JSON object";
    return false;
  }
  MatchRecordingSettings s = *out;
  if (j.contains("trigger_mode")) {
    if (!j["trigger_mode"].is_string()) {
      if (error) *error = "match_recording.trigger_mode must be a string";
      return false;
    }
    const std::string mode = j["trigger_mode"].get<std::string>();
    if (!IsValidMatchRecTriggerMode(mode)) {
      if (error) {
        *error =
            "match_recording.trigger_mode must be one of off, fms_match, "
            "fms_attached, any_enabled";
      }
      return false;
    }
    s.trigger_mode = mode;
  }
  if (j.contains("target_fps")) {
    if (!IsFiniteNumber(j["target_fps"], &s.target_fps) ||
        s.target_fps < kMinMatchRecTargetFps ||
        s.target_fps > kMaxMatchRecTargetFps) {
      if (error) *error = "match_recording.target_fps must be in [5, 60]";
      return false;
    }
  }
  if (j.contains("bitrate_kbps")) {
    if (!j["bitrate_kbps"].is_number_integer()) {
      if (error) *error = "match_recording.bitrate_kbps must be an integer";
      return false;
    }
    const int64_t v = j["bitrate_kbps"].get<int64_t>();
    if (v < kMinMatchRecBitrateKbps || v > kMaxMatchRecBitrateKbps) {
      if (error) *error = "match_recording.bitrate_kbps must be in [500, 12000]";
      return false;
    }
    s.bitrate_kbps = static_cast<int>(v);
  }
  if (j.contains("max_dimension_px")) {
    if (!j["max_dimension_px"].is_number_integer()) {
      if (error) *error = "match_recording.max_dimension_px must be an integer";
      return false;
    }
    const int64_t v = j["max_dimension_px"].get<int64_t>();
    if (v < kMinMatchRecMaxDimensionPx || v > kMaxMatchRecMaxDimensionPx) {
      if (error) {
        *error = "match_recording.max_dimension_px must be in [320, 1920]";
      }
      return false;
    }
    s.max_dimension_px = static_cast<int>(v);
  }
  if (j.contains("stop_grace_s")) {
    if (!IsFiniteNumber(j["stop_grace_s"], &s.stop_grace_s) ||
        s.stop_grace_s < kMinMatchRecStopGraceS ||
        s.stop_grace_s > kMaxMatchRecStopGraceS) {
      if (error) *error = "match_recording.stop_grace_s must be in [0, 60]";
      return false;
    }
  }
  if (j.contains("max_duration_s")) {
    if (!IsFiniteNumber(j["max_duration_s"], &s.max_duration_s) ||
        s.max_duration_s < kMinMatchRecMaxDurationS ||
        s.max_duration_s > kMaxMatchRecMaxDurationS) {
      if (error) {
        *error = "match_recording.max_duration_s must be in [30, 1800]";
      }
      return false;
    }
  }
  if (j.contains("fragment_interval_s")) {
    if (!IsFiniteNumber(j["fragment_interval_s"], &s.fragment_interval_s) ||
        s.fragment_interval_s < kMinMatchRecFragmentIntervalS ||
        s.fragment_interval_s > kMaxMatchRecFragmentIntervalS) {
      if (error) {
        *error = "match_recording.fragment_interval_s must be in [0.5, 5.0]";
      }
      return false;
    }
  }
  if (j.contains("max_disk_bytes")) {
    if (!j["max_disk_bytes"].is_number_integer()) {
      if (error) *error = "match_recording.max_disk_bytes must be an integer";
      return false;
    }
    uint64_t v = 0;
    if (j["max_disk_bytes"].is_number_unsigned()) {
      v = j["max_disk_bytes"].get<uint64_t>();
    } else {
      const int64_t sv = j["max_disk_bytes"].get<int64_t>();
      if (sv < 0) {
        if (error) {
          *error = "match_recording.max_disk_bytes must be in [64 MiB, 512 GiB]";
        }
        return false;
      }
      v = static_cast<uint64_t>(sv);
    }
    if (v < kMinMatchRecMaxDiskBytes || v > kMaxMatchRecMaxDiskBytes) {
      if (error) {
        *error = "match_recording.max_disk_bytes must be in [64 MiB, 512 GiB]";
      }
      return false;
    }
    s.max_disk_bytes = v;
  }
  if (j.contains("record_telemetry")) {
    if (!j["record_telemetry"].is_boolean()) {
      if (error) *error = "match_recording.record_telemetry must be boolean";
      return false;
    }
    s.record_telemetry = j["record_telemetry"].get<bool>();
  }
  *out = std::move(s);
  return true;
}

nlohmann::json ExportJson(const VisionConfig& config) {
  nlohmann::json cams = nlohmann::json::object();
  for (const auto& [key, entry] : config.cameras) {
    nlohmann::json ej = entry.ToJson();
    if (entry.stable_key.empty()) {
      ej["stable_key"] = key;
    }
    cams[key] = std::move(ej);
  }
  return {
      {"schema_version", config.schema_version},
      {"match_lock", config.match_lock},
      {"fms_stream_policy", config.fms_stream_policy},
      {"disagreement_threshold_m", config.disagreement_threshold_m},
      {"disagreement_threshold_deg", config.disagreement_threshold_deg},
      {"field_layout_path", config.field_layout_path},
      {"nt4", config.nt4.ToJson()},
      {"match_recording", config.match_recording.ToJson()},
      {"cameras", std::move(cams)},
  };
}

std::string ExportJsonString(const VisionConfig& config, int indent) {
  return ExportJson(config).dump(indent);
}

bool ImportJson(const nlohmann::json& j, VisionConfig* out,
                std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "config root must be a JSON object";
    return false;
  }

  VisionConfig cfg;
  if (j.contains("schema_version")) {
    if (!j["schema_version"].is_number_integer() ||
        j["schema_version"].get<int64_t>() < 1 ||
        j["schema_version"].get<int64_t>() >
            static_cast<int64_t>(kConfigSchemaVersion)) {
      if (error) *error = "unsupported config schema_version";
      return false;
    }
    cfg.schema_version = j["schema_version"].get<uint32_t>();
  }
  if (j.contains("match_lock")) {
    if (!j["match_lock"].is_boolean()) {
      if (error) *error = "match_lock must be boolean";
      return false;
    }
    cfg.match_lock = j["match_lock"].get<bool>();
  }
  if (j.contains("fms_stream_policy")) {
    if (!j["fms_stream_policy"].is_string() ||
        !IsValidFmsStreamPolicy(j["fms_stream_policy"].get<std::string>())) {
      if (error) {
        *error =
            "fms_stream_policy must be one of 'low_bw', 'shed', or 'normal'";
      }
      return false;
    }
    cfg.fms_stream_policy = j["fms_stream_policy"].get<std::string>();
  }
  if (j.contains("disagreement_threshold_m")) {
    if (!IsFiniteNumber(j["disagreement_threshold_m"],
                        &cfg.disagreement_threshold_m) ||
        cfg.disagreement_threshold_m <= 0.0 ||
        cfg.disagreement_threshold_m > kMaxDisagreementThresholdM) {
      if (error) *error = "disagreement_threshold_m must be in (0, 20]";
      return false;
    }
  }
  if (j.contains("disagreement_threshold_deg")) {
    if (!IsFiniteNumber(j["disagreement_threshold_deg"],
                        &cfg.disagreement_threshold_deg) ||
        cfg.disagreement_threshold_deg <= 0.0 ||
        cfg.disagreement_threshold_deg > kMaxDisagreementThresholdDeg) {
      if (error) *error = "disagreement_threshold_deg must be in (0, 180]";
      return false;
    }
  }
  if (j.contains("field_layout_path")) {
    if (!j["field_layout_path"].is_string()) {
      if (error) *error = "field_layout_path must be a string";
      return false;
    }
    cfg.field_layout_path = j["field_layout_path"].get<std::string>();
  }
  if (j.contains("nt4")) {
    if (!Nt4SettingsFromJson(j["nt4"], &cfg.nt4, error)) {
      return false;
    }
  }
  if (j.contains("match_recording")) {
    if (!MatchRecordingSettingsFromJson(j["match_recording"],
                                        &cfg.match_recording, error)) {
      return false;
    }
  }
  if (j.contains("cameras")) {
    if (!j["cameras"].is_object()) {
      if (error) {
        *error =
            "cameras must be a JSON object keyed by stable_key (never an array/index)";
      }
      return false;
    }
    for (auto it = j["cameras"].begin(); it != j["cameras"].end(); ++it) {
      if (it.key().empty()) {
        if (error) *error = "cameras contains an empty stable_key";
        return false;
      }
      CameraConfigEntry entry;
      std::string cam_err;
      if (!CameraConfigEntryFromJson(it.value(), &entry, &cam_err)) {
        if (error) *error = "cameras[" + it.key() + "]: " + cam_err;
        return false;
      }
      if (entry.stable_key.empty()) {
        entry.stable_key = it.key();
      } else if (entry.stable_key != it.key()) {
        if (error) {
          *error = "cameras[" + it.key() + "].stable_key ('" +
                   entry.stable_key + "') must match map key";
        }
        return false;
      }
      cfg.cameras[it.key()] = std::move(entry);
    }
  }

  *out = std::move(cfg);
  return true;
}

bool ImportJsonString(std::string_view json_text, VisionConfig* out,
                      std::string* error) {
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_text.begin(), json_text.end());
  } catch (const std::exception& e) {
    if (error) *error = std::string("JSON parse error: ") + e.what();
    return false;
  }
  return ImportJson(parsed, out, error);
}

bool SaveToFile(const std::filesystem::path& path, const VisionConfig& config,
                std::string* error) {
  if (path.empty()) {
    if (error) *error = "config file path is empty";
    return false;
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error) {
        *error = "failed to create parent directory: " + ec.message();
      }
      return false;
    }
  }

  const std::string payload =
      ExportJsonString(config, kConfigJsonIndentSpaces) + "\n";
  static std::atomic<uint64_t> next_tmp_seq{1};
  const auto pid = static_cast<unsigned long>(::getpid());
  const int64_t now_ns = steady_now_ns();
  std::filesystem::path tmp_path;
  int fd = -1;
  int open_errno = 0;
  for (int attempt = 0; attempt < kMaxSaveTempFileAttempts; ++attempt) {
    const uint64_t seq = next_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    tmp_path = path.string() + ".tmp." + std::to_string(pid) + "." +
               std::to_string(now_ns) + "." + std::to_string(seq);
    fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                kConfigFilePermissions);
    if (fd >= 0) break;
    open_errno = errno;
    if (open_errno != EEXIST) break;
  }
  if (fd < 0) {
    if (error) {
      *error = "failed to open temp config file '" + tmp_path.string() +
               "': " + std::strerror(open_errno);
    }
    return false;
  }

  const bool wrote = WriteAllFd(fd, payload.data(), payload.size());
  bool synced = wrote;
  if (synced) {
#if defined(__APPLE__)
    if (::fcntl(fd, F_FULLFSYNC) != 0) {
      synced = (::fsync(fd) == 0);
    }
#else
    synced = (::fsync(fd) == 0);
#endif
  }
  const int saved_errno = errno;
  ::close(fd);

  if (!wrote || !synced) {
    std::filesystem::remove(tmp_path, ec);
    if (error) {
      *error = "failed to write/fsync temp config file: " +
               std::string(std::strerror(saved_errno));
    }
    return false;
  }

  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    const int ren_errno = errno;
    std::filesystem::remove(tmp_path, ec);
    if (error) {
      *error = "atomic rename failed: " + std::string(std::strerror(ren_errno));
    }
    return false;
  }
  const std::filesystem::path dir_path =
      path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  const int dir_fd = ::open(dir_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (dir_fd >= 0) {
#if defined(__APPLE__)
    if (::fcntl(dir_fd, F_FULLFSYNC) != 0) {
      (void)::fsync(dir_fd);
    }
#else
    (void)::fsync(dir_fd);
#endif
    ::close(dir_fd);
  }
  return true;
}

bool ImportJsonWithWarnings(const nlohmann::json& j, VisionConfig* out,
                            std::vector<std::string>* warnings,
                            std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "config root must be a JSON object";
    return false;
  }

  auto warn = [&](std::string msg) {
    if (warnings) warnings->push_back(std::move(msg));
  };

  VisionConfig cfg;
  if (j.contains("schema_version")) {
    if (!j["schema_version"].is_number_integer() ||
        j["schema_version"].get<int64_t>() < 1 ||
        j["schema_version"].get<int64_t>() >
            static_cast<int64_t>(kConfigSchemaVersion)) {
      warn("unsupported config schema_version; using default " +
           std::to_string(kConfigSchemaVersion));
    } else {
      cfg.schema_version = j["schema_version"].get<uint32_t>();
    }
  }
  if (j.contains("match_lock")) {
    if (!j["match_lock"].is_boolean()) {
      warn("match_lock must be boolean; reset to default false");
    } else {
      cfg.match_lock = j["match_lock"].get<bool>();
    }
  }
  if (j.contains("fms_stream_policy")) {
    if (!j["fms_stream_policy"].is_string() ||
        !IsValidFmsStreamPolicy(j["fms_stream_policy"].get<std::string>())) {
      warn("fms_stream_policy must be one of 'low_bw', 'shed', or 'normal'; "
           "reset to default 'low_bw'");
    } else {
      cfg.fms_stream_policy = j["fms_stream_policy"].get<std::string>();
    }
  }
  if (j.contains("disagreement_threshold_m")) {
    double v = 0.0;
    if (!IsFiniteNumber(j["disagreement_threshold_m"], &v) || v <= 0.0 ||
        v > kMaxDisagreementThresholdM) {
      warn("disagreement_threshold_m out of range (0, 20]; reset to default");
    } else {
      cfg.disagreement_threshold_m = v;
    }
  }
  if (j.contains("disagreement_threshold_deg")) {
    double v = 0.0;
    if (!IsFiniteNumber(j["disagreement_threshold_deg"], &v) || v <= 0.0 ||
        v > kMaxDisagreementThresholdDeg) {
      warn("disagreement_threshold_deg out of range (0, 180]; reset to default");
    } else {
      cfg.disagreement_threshold_deg = v;
    }
  }
  if (j.contains("field_layout_path")) {
    if (!j["field_layout_path"].is_string()) {
      warn("field_layout_path must be a string; reset to empty");
    } else {
      cfg.field_layout_path = j["field_layout_path"].get<std::string>();
    }
  }

  if (j.contains("nt4")) {
    const auto& jn = j["nt4"];
    if (!jn.is_object()) {
      warn("nt4 must be a JSON object; reset to defaults");
    } else {
      Nt4Settings& n = cfg.nt4;
      if (jn.contains("enabled")) {
        if (jn["enabled"].is_boolean()) {
          n.enabled = jn["enabled"].get<bool>();
        } else {
          warn("nt4.enabled must be boolean; reset to default");
        }
      }
      if (jn.contains("server_host")) {
        if (jn["server_host"].is_string() &&
            IsValidNt4ServerHost(jn["server_host"].get<std::string>())) {
          n.server_host = jn["server_host"].get<std::string>();
        } else {
          warn("nt4.server_host invalid; reset to default");
        }
      }
      if (jn.contains("server_port")) {
        if (jn["server_port"].is_number_integer() &&
            jn["server_port"].get<int64_t>() >= kMinTcpPort &&
            jn["server_port"].get<int64_t>() <= kMaxTcpPort) {
          n.server_port =
              static_cast<uint16_t>(jn["server_port"].get<int64_t>());
        } else {
          warn("nt4.server_port out of range [1, 65535]; reset to default");
        }
      }
      if (jn.contains("team_number")) {
        if (jn["team_number"].is_number_integer() &&
            jn["team_number"].get<int64_t>() >= 0 &&
            jn["team_number"].get<int64_t>() <= kMaxConfigFrcTeamNumber) {
          n.team_number = static_cast<int>(jn["team_number"].get<int64_t>());
        } else {
          warn("nt4.team_number out of range [0, " +
               std::to_string(kMaxConfigFrcTeamNumber) + "]; reset to default");
        }
      }
      if (jn.contains("client_name")) {
        if (jn["client_name"].is_string()) {
          n.client_name = jn["client_name"].get<std::string>();
        } else {
          warn("nt4.client_name must be a string; reset to default");
        }
      }
      if (jn.contains("table_prefix")) {
        if (jn["table_prefix"].is_string() &&
            IsValidNt4TablePrefix(jn["table_prefix"].get<std::string>())) {
          n.table_prefix = jn["table_prefix"].get<std::string>();
        } else {
          warn("nt4.table_prefix invalid; reset to default");
        }
      }
      if (jn.contains("reconnect_interval_ms")) {
        if (jn["reconnect_interval_ms"].is_number_integer() &&
            jn["reconnect_interval_ms"].get<int64_t>() >=
                kMinNt4ReconnectIntervalMs &&
            jn["reconnect_interval_ms"].get<int64_t>() <=
                kMaxNt4ReconnectIntervalMs) {
          n.reconnect_interval_ms =
              static_cast<int>(jn["reconnect_interval_ms"].get<int64_t>());
        } else {
          warn("nt4.reconnect_interval_ms out of range [50, 600000]; reset to default");
        }
      }
      if (jn.contains("rtt_sync_interval_ms")) {
        if (jn["rtt_sync_interval_ms"].is_number_integer() &&
            jn["rtt_sync_interval_ms"].get<int64_t>() >=
                kMinNt4RttSyncIntervalMs &&
            jn["rtt_sync_interval_ms"].get<int64_t>() <=
                kMaxNt4RttSyncIntervalMs) {
          n.rtt_sync_interval_ms =
              static_cast<int>(jn["rtt_sync_interval_ms"].get<int64_t>());
        } else {
          warn("nt4.rtt_sync_interval_ms out of range [100, 600000]; reset to default");
        }
      }
      if (jn.contains("publish_detections_json")) {
        if (jn["publish_detections_json"].is_boolean()) {
          n.publish_detections_json = jn["publish_detections_json"].get<bool>();
        } else {
          warn("nt4.publish_detections_json must be boolean; reset to default");
        }
      }
      if (jn.contains("use_imu_prior")) {
        if (jn["use_imu_prior"].is_boolean()) {
          n.use_imu_prior = jn["use_imu_prior"].get<bool>();
        } else {
          warn("nt4.use_imu_prior must be boolean; reset to default");
        }
      }
      if (jn.contains("gyro_rotation2d_topic")) {
        if (jn["gyro_rotation2d_topic"].is_string() &&
            IsValidNt4TopicPath(jn["gyro_rotation2d_topic"].get<std::string>())) {
          n.gyro_rotation2d_topic =
              jn["gyro_rotation2d_topic"].get<std::string>();
        } else {
          warn("nt4.gyro_rotation2d_topic invalid; reset to default");
        }
      }
    }
  }

  if (j.contains("match_recording")) {
    if (!j["match_recording"].is_object()) {
      warn("match_recording must be a JSON object; using defaults");
    } else {
      const auto& jmr = j["match_recording"];
      auto& mr = cfg.match_recording;
      auto apply_field = [&](const char* key) {
        if (!jmr.contains(key)) return;
        nlohmann::json single = nlohmann::json::object();
        single[key] = jmr[key];
        std::string ferr;
        if (!MatchRecordingSettingsFromJson(single, &mr, &ferr)) {
          warn(ferr + "; reset to default");
        }
      };
      apply_field("trigger_mode");
      apply_field("target_fps");
      apply_field("bitrate_kbps");
      apply_field("max_dimension_px");
      apply_field("stop_grace_s");
      apply_field("max_duration_s");
      apply_field("fragment_interval_s");
      apply_field("max_disk_bytes");
      apply_field("record_telemetry");
    }
  }

  if (j.contains("cameras")) {
    if (!j["cameras"].is_object()) {
      warn("cameras must be a JSON object keyed by stable_key; skipped");
    } else {
      for (auto it = j["cameras"].begin(); it != j["cameras"].end(); ++it) {
        const std::string& key = it.key();
        const auto& jc = it.value();
        if (key.empty()) {
          warn("cameras contains an empty stable_key; skipped");
          continue;
        }
        if (!jc.is_object()) {
          warn("cameras[" + key + "] must be a JSON object; skipped");
          continue;
        }

        CameraConfigEntry entry;
        entry.stable_key = key;
        entry.extrinsics = std::nullopt;
        if (jc.contains("stable_key")) {
          if (!jc["stable_key"].is_string() ||
              (!jc["stable_key"].get<std::string>().empty() &&
               jc["stable_key"].get<std::string>() != key)) {
            warn("cameras[" + key +
                 "].stable_key mismatch or invalid; using map key");
          }
        }
        if (jc.contains("name")) {
          if (jc["name"].is_string() && !jc["name"].get<std::string>().empty()) {
            entry.name = jc["name"].get<std::string>();
          } else {
            warn("cameras[" + key + "].name invalid; reset to default");
          }
        }
        if (jc.contains("usb_port")) {
          if (jc["usb_port"].is_string()) {
            entry.usb_port = jc["usb_port"].get<std::string>();
          } else {
            warn("cameras[" + key + "].usb_port must be a string; reset");
          }
        }
        if (jc.contains("hardware_id")) {
          if (jc["hardware_id"].is_string()) {
            entry.hardware_id = jc["hardware_id"].get<std::string>();
          } else {
            warn("cameras[" + key + "].hardware_id must be a string; reset");
          }
        }
        if (jc.contains("enabled")) {
          if (jc["enabled"].is_boolean()) {
            entry.enabled = jc["enabled"].get<bool>();
          } else {
            warn("cameras[" + key + "].enabled must be boolean; reset");
          }
        }
        if (jc.contains("requested_mode")) {
          const auto& jm = jc["requested_mode"];
          if (!jm.is_object()) {
            warn("cameras[" + key +
                 "].requested_mode must be object; reset to default");
          } else {
            if (jm.contains("width")) {
              if (jm["width"].is_number_integer() &&
                  jm["width"].get<int64_t>() > 0 &&
                  jm["width"].get<int64_t>() <= kMaxImageDimensionPx) {
                entry.requested_mode.width = jm["width"].get<uint32_t>();
              } else {
                warn("cameras[" + key +
                     "].requested_mode.width out of range; reset to default");
              }
            }
            if (jm.contains("height")) {
              if (jm["height"].is_number_integer() &&
                  jm["height"].get<int64_t>() > 0 &&
                  jm["height"].get<int64_t>() <= kMaxImageDimensionPx) {
                entry.requested_mode.height = jm["height"].get<uint32_t>();
              } else {
                warn("cameras[" + key +
                     "].requested_mode.height out of range; reset to default");
              }
            }
            if (jm.contains("fps")) {
              double fps = 0.0;
              if (IsFiniteNumber(jm["fps"], &fps) && fps > 0.0 &&
                  fps <= kMaxCameraModeFps) {
                entry.requested_mode.fps = fps;
              } else {
                warn("cameras[" + key +
                     "].requested_mode.fps out of range; reset to default");
              }
            }
            if (jm.contains("format")) {
              PixelFormat fmt = entry.requested_mode.format;
              if (jm["format"].is_string() &&
                  PixelFormatFromString(jm["format"].get<std::string>(), &fmt)) {
                entry.requested_mode.format = fmt;
              } else {
                warn("cameras[" + key +
                     "].requested_mode.format invalid; reset to default");
              }
            }
          }
        }
        if (jc.contains("controls")) {
          const auto& jctl = jc["controls"];
          if (!jctl.is_object()) {
            warn("cameras[" + key + "].controls must be object; reset");
          } else {
            if (jctl.contains("exposure_ms")) {
              double v = 0.0;
              if (IsFiniteNumber(jctl["exposure_ms"], &v) && v >= 0.0 &&
                  v <= kMaxControlExposureMs) {
                entry.controls.exposure_ms = v;
              } else {
                warn("cameras[" + key +
                     "].controls.exposure_ms out of range; reset to default");
              }
            }
            if (jctl.contains("gain")) {
              double v = 0.0;
              if (IsFiniteNumber(jctl["gain"], &v) && v >= 0.0 &&
                  v <= kMaxControlGain) {
                entry.controls.gain = v;
              } else {
                warn("cameras[" + key +
                     "].controls.gain out of range; reset to default");
              }
            }
            if (jctl.contains("auto_exposure")) {
              if (jctl["auto_exposure"].is_boolean()) {
                entry.controls.auto_exposure = jctl["auto_exposure"].get<bool>();
              } else {
                warn("cameras[" + key +
                     "].controls.auto_exposure must be boolean; reset");
              }
            }
            if (jctl.contains("auto_gain")) {
              if (jctl["auto_gain"].is_boolean()) {
                entry.controls.auto_gain = jctl["auto_gain"].get<bool>();
              } else {
                warn("cameras[" + key +
                     "].controls.auto_gain must be boolean; reset");
              }
            }
            if (jctl.contains("blur_capped_ae")) {
              if (jctl["blur_capped_ae"].is_boolean()) {
                entry.controls.blur_capped_ae =
                    jctl["blur_capped_ae"].get<bool>();
              } else {
                warn("cameras[" + key +
                     "].controls.blur_capped_ae must be boolean; reset");
              }
            }
            if (jctl.contains("max_auto_exposure_ms")) {
              double v = 0.0;
              if (IsFiniteNumber(jctl["max_auto_exposure_ms"], &v) &&
                  IsValidBlurCappedMaxExposureMs(v)) {
                entry.controls.max_auto_exposure_ms = v;
              } else {
                warn("cameras[" + key +
                     "].controls.max_auto_exposure_ms out of range; reset to default");
              }
            }
            if (entry.controls.blur_capped_ae) {
              entry.controls.auto_exposure = false;
              entry.controls.auto_gain = false;
              entry.controls.exposure_ms = std::clamp(
                  entry.controls.exposure_ms, kMinBlurCappedMaxExposureMs,
                  entry.controls.max_auto_exposure_ms);
            }
          }
        }
        if (jc.contains("detector")) {
          if (!jc["detector"].is_object()) {
            warn("cameras[" + key + "].detector must be object; reset");
          } else {
            try {
              entry.detector.ApplyJsonPatch(jc["detector"]);
            } catch (const std::exception& ex) {
              entry.detector = DetectorSettings{};
              warn("cameras[" + key + "].detector invalid (" + ex.what() +
                   "); reset to defaults");
            }
          }
        }
        if (jc.contains("pipeline_stages")) {
          const auto& jps = jc["pipeline_stages"];
          if (!jps.is_array()) {
            entry.pipeline_stages.clear();
            entry.pipeline_stages_valid = false;
            entry.pipeline_stages_error =
                "pipeline_stages must be a JSON array";
            entry.raw_invalid_pipeline_stages = jps;
            warn("cameras[" + key + "].pipeline_stages invalid (" +
                 entry.pipeline_stages_error + "); camera faulted");
          } else if (jps.size() > kMaxPipelineStages) {
            entry.pipeline_stages.clear();
            entry.pipeline_stages_valid = false;
            entry.pipeline_stages_error =
                "pipeline_stages exceeds maximum of " +
                std::to_string(kMaxPipelineStages) + " stages";
            entry.raw_invalid_pipeline_stages = jps;
            warn("cameras[" + key + "].pipeline_stages invalid (" +
                 entry.pipeline_stages_error + "); camera faulted");
          } else {
            std::vector<PipelineStageSpec> parsed_stages;
            std::unordered_set<std::string> seen_stage_ids;
            std::string first_err;
            for (size_t i = 0; i < jps.size(); ++i) {
              PipelineStageSpec spec;
              std::string stage_err;
              if (!PipelineStageSpecFromJson(jps[i], &spec, &stage_err)) {
                const std::string detail = "pipeline_stages[" +
                                           std::to_string(i) + "]: " + stage_err;
                warn("cameras[" + key + "]." + detail + "; camera faulted");
                if (first_err.empty()) first_err = detail;
                continue;
              }
              if (!seen_stage_ids.insert(spec.id).second) {
                const std::string detail = "pipeline_stages[" +
                                           std::to_string(i) +
                                           "]: duplicate pipeline stage id '" +
                                           spec.id + "'";
                warn("cameras[" + key + "]." + detail + "; camera faulted");
                if (first_err.empty()) first_err = detail;
                continue;
              }
              parsed_stages.push_back(std::move(spec));
            }
            if (!first_err.empty()) {
              entry.pipeline_stages.clear();
              entry.pipeline_stages_valid = false;
              entry.pipeline_stages_error = first_err;
              entry.raw_invalid_pipeline_stages = jps;
            } else if (!HasAnyEnabledStage(parsed_stages)) {
              entry.pipeline_stages.clear();
              entry.pipeline_stages_valid = false;
              entry.pipeline_stages_error =
                  "pipeline_stages must include at least one enabled stage";
              entry.raw_invalid_pipeline_stages = jps;
              warn("cameras[" + key + "].pipeline_stages invalid (" +
                   entry.pipeline_stages_error + "); camera faulted");
            } else {
              entry.pipeline_stages = std::move(parsed_stages);
              entry.pipeline_stages_valid = true;
              entry.pipeline_stages_error.clear();
              entry.raw_invalid_pipeline_stages.reset();
            }
          }
        }
        if (jc.contains("stream")) {
          const auto& js = jc["stream"];
          if (!js.is_object()) {
            warn("cameras[" + key + "].stream must be object; reset");
          } else {
            if (js.contains("enabled")) {
              if (js["enabled"].is_boolean()) {
                entry.stream.enabled = js["enabled"].get<bool>();
              } else {
                warn("cameras[" + key + "].stream.enabled invalid; reset");
              }
            }
            if (js.contains("max_fps")) {
              double v = 0.0;
              if (IsFiniteNumber(js["max_fps"], &v) && v > 0.0 &&
                  v <= kMaxStreamFps) {
                entry.stream.max_fps = v;
              } else {
                warn("cameras[" + key + "].stream.max_fps out of range; reset");
              }
            }
            if (js.contains("scale")) {
              double v = 0.0;
              if (IsFiniteNumber(js["scale"], &v) &&
                  v > kMinStreamScaleExclusive && v <= kMaxStreamScale) {
                entry.stream.scale = v;
              } else {
                warn("cameras[" + key + "].stream.scale out of range; reset");
              }
            }
            if (js.contains("quality")) {
              if (js["quality"].is_number_integer() &&
                  js["quality"].get<int64_t>() >= kMinStreamQuality &&
                  js["quality"].get<int64_t>() <= kMaxStreamQuality) {
                entry.stream.quality =
                    static_cast<int>(js["quality"].get<int64_t>());
              } else {
                warn("cameras[" + key + "].stream.quality out of range; reset");
              }
            }
          }
        }
        bool legacy_ext_valid = true;
        bool extrinsics_valid_warned = false;
        if (jc.contains("extrinsics_valid")) {
          if (jc["extrinsics_valid"].is_boolean()) {
            legacy_ext_valid = jc["extrinsics_valid"].get<bool>();
          } else {
            legacy_ext_valid = false;
            extrinsics_valid_warned = true;
            entry.extrinsics_error = "extrinsics_valid must be boolean";
            warn("cameras[" + key +
                 "].extrinsics_valid must be boolean; marked absent");
          }
        }
        if (jc.contains("extrinsics")) {
          const auto& je = jc["extrinsics"];
          if (je.is_null()) {
            entry.extrinsics = std::nullopt;
            entry.raw_invalid_extrinsics.reset();
            entry.extrinsics_error = "mount extrinsics absent";
            if (!extrinsics_valid_warned) {
              warn("cameras[" + key + "].extrinsics is absent; marked invalid");
            }
          } else {
            std::string ext_err;
            auto parsed = ParseOrMergeCameraExtrinsicsJson(
                je, /*base=*/std::nullopt, &ext_err);
            if (!parsed.has_value()) {
              entry.extrinsics = std::nullopt;
              entry.raw_invalid_extrinsics = je;
              entry.extrinsics_error =
                  ext_err.empty() ? "invalid extrinsics" : ext_err;
              warn("cameras[" + key + "].extrinsics invalid (" +
                   entry.extrinsics_error + "); marked invalid");
            } else if (!legacy_ext_valid) {
              entry.extrinsics = std::nullopt;
              entry.raw_invalid_extrinsics = je;
              entry.extrinsics_error = "extrinsics_valid is false";
              if (!extrinsics_valid_warned) {
                warn("cameras[" + key +
                     "].extrinsics_valid is false; marked invalid");
              }
            } else {
              entry.extrinsics = *parsed;
              entry.raw_invalid_extrinsics.reset();
              entry.extrinsics_error.clear();
            }
          }
        } else {
          entry.extrinsics = std::nullopt;
          entry.raw_invalid_extrinsics.reset();
          entry.extrinsics_error = "extrinsics missing";
          if (!extrinsics_valid_warned) {
            if (!legacy_ext_valid) {
              warn("cameras[" + key +
                   "].extrinsics_valid is false; marked invalid");
            } else {
              warn("cameras[" + key +
                   "].extrinsics missing; marked absent");
            }
          }
        }
        if (jc.contains("latency_offset_ms")) {
          double lat = 0.0;
          if (!IsFiniteNumber(jc["latency_offset_ms"], &lat)) {
            warn("cameras[" + key +
                 "].latency_offset_ms non-finite; reset to 0.0");
          } else {
            if (lat < -kMaxLatencyOffsetMs || lat > kMaxLatencyOffsetMs) {
              warn("cameras[" + key +
                   "].latency_offset_ms out of range; clamped to [-500, 500]");
            }
            entry.latency_offset_ms =
                std::clamp(lat, -kMaxLatencyOffsetMs, kMaxLatencyOffsetMs);
          }
        }
        if (jc.contains("calibrations")) {
          if (!jc["calibrations"].is_object()) {
            warn("cameras[" + key + "].calibrations must be object; skipped");
          } else {
            for (auto cal_it = jc["calibrations"].begin();
                 cal_it != jc["calibrations"].end(); ++cal_it) {
              CalibrationRecord rec;
              std::string normalized_from_label;
              std::string cal_err;
              if (!ParseCalibrationRecordJson(
                      cal_it.value(), &rec,
                      /*allow_normalize_unknown_rms_label=*/true,
                      &normalized_from_label, &cal_err)) {
                warn("cameras[" + key + "].calibrations[" + cal_it.key() +
                     "] invalid (" + cal_err + "); skipped");
                continue;
              }
              const std::string expected_key = CameraConfigEntry::ResolutionKey(
                  static_cast<uint32_t>(rec.camera_model.width),
                  static_cast<uint32_t>(rec.camera_model.height));
              if (cal_it.key() != expected_key) {
                warn("cameras[" + key + "].calibrations[" + cal_it.key() +
                     "] resolution mismatch (expected " + expected_key +
                     "); skipped");
                continue;
              }
              if (!normalized_from_label.empty()) {
                warn("cameras[" + key + "].calibrations[" + cal_it.key() +
                     "] had unknown reproj_error_px (-1.0) paired with "
                     "quality_label '" +
                     normalized_from_label + "'; normalized to 'Unknown'");
              }
              if (rec.quality_label == "Unknown" || rec.reproj_error_px < 0.0) {
                warn("cameras[" + key + "].calibrations[" + cal_it.key() +
                     "] has unknown RMS reprojection error; verify accuracy "
                     "before competition");
              }
              entry.calibrations[cal_it.key()] = std::move(rec);
            }
          }
        }

        cfg.cameras[key] = std::move(entry);
      }
    }
  }

  *out = std::move(cfg);
  return true;
}

bool LoadFromFile(const std::filesystem::path& path, VisionConfig* out,
                  std::string* error) {
  if (!out) return false;
  std::ifstream in(path);
  if (!in.is_open()) {
    if (error) *error = "failed to open config file: " + path.string();
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ImportJsonString(ss.str(), out, error);
}

bool LoadFromFileWithWarnings(const std::filesystem::path& path,
                              VisionConfig* out,
                              std::vector<std::string>* warnings,
                              std::string* error) {
  if (warnings) warnings->clear();
  if (!out) return false;
  std::ifstream in(path);
  if (!in.is_open()) {
    if (error) *error = "failed to open config file: " + path.string();
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(text.begin(), text.end());
  } catch (const std::exception& e) {
    if (error) *error = std::string("JSON parse error: ") + e.what();
    return false;
  }
  return ImportJsonWithWarnings(parsed, out, warnings, error);
}

std::string EffectiveCameraHardwareId(const CameraConfigEntry& entry) {
  if (!entry.hardware_id.empty()) {
    return entry.hardware_id;
  }
  return ExtractMacOsUsbVidPidFromUniqueId(entry.stable_key);
}

bool IsCameraEntryConfigured(const CameraConfigEntry& entry) noexcept {
  return entry.HasValidExtrinsics() || !entry.calibrations.empty() ||
         entry.raw_invalid_extrinsics.has_value();
}

std::optional<std::string> FindUniqueRebindCandidate(
    std::string_view incoming_hardware_id,
    const std::vector<RebindCandidateDevice>& live_devices,
    const std::vector<RebindCandidateDevice>& matched_live_slots,
    const std::vector<RebindCandidateDevice>& offline_saved_slots) {
  if (incoming_hardware_id.empty()) {
    return std::nullopt;
  }

  size_t live_matches = 0;
  for (const auto& dev : live_devices) {
    if (dev.hardware_id == incoming_hardware_id) {
      ++live_matches;
    }
  }
  if (live_matches != 1) {
    return std::nullopt;
  }

  for (const auto& slot : matched_live_slots) {
    if (slot.hardware_id == incoming_hardware_id) {
      return std::nullopt;
    }
  }

  size_t offline_matches = 0;
  std::string matched_key;
  for (const auto& slot : offline_saved_slots) {
    if (slot.hardware_id == incoming_hardware_id) {
      ++offline_matches;
      matched_key = slot.stable_key;
    }
  }
  if (offline_matches != 1 || matched_key.empty()) {
    return std::nullopt;
  }
  return matched_key;
}

uint64_t ConfigContentHash(const VisionConfig& config) {
  // nlohmann::json uses std::map internally so dump() is canonical & sorted.
  const std::string canonical = ExportJson(config).dump();
  return Fnv1a64(canonical);
}

bool IsConfigDirty(const VisionConfig& current, uint64_t saved_hash) {
  return ConfigContentHash(current) != saved_hash;
}

std::filesystem::path DefaultConfigPath() {
  const char* env_override = std::getenv("VISION_CONFIG_PATH");
  if (env_override && env_override[0] != '\0') {
    return std::filesystem::path(env_override);
  }
  const char* home = std::getenv("HOME");
  std::filesystem::path base =
      (home && home[0] != '\0') ? std::filesystem::path(home)
                                : std::filesystem::temp_directory_path();
#if defined(__APPLE__)
  return base / "Library" / "Application Support" / "frc-vision" /
         "config.json";
#else
  return base / ".config" / "frc-vision" / "config.json";
#endif
}

}  // namespace vision
