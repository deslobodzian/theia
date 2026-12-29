#include "core/field_layout.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "core/sha256.hpp"

namespace vision {
namespace {

constexpr double kQuatNormEps = 1e-12;
constexpr double kLayoutJsonQuatMinNorm = 1e-9;
constexpr size_t kLayoutHashShortChars = 16;

// Synthetic renderer background & geometry margins.
constexpr int kBgGradientHalfSwing = 18;
constexpr int kBgGradientFullSwing = 36;
constexpr int kBgCheckerDelta = 6;
constexpr int kBgMinGray = 40;
constexpr int kBgMaxGray = 215;
constexpr int kBgCheckerShiftBits = 6;
constexpr int32_t kMaxVisibilityMaskTagId = 64;
constexpr double kRenderMinCornerDepthM = 0.1;
constexpr double kRenderImageMarginPx = 4.0;
constexpr double kRenderMinOuterDepthM = 0.05;
constexpr double kRenderQuietZoneScale = 1.15;
constexpr int kRenderBboxPadPx = 2;
constexpr double kRenderRayPlaneEps = 1e-9;
constexpr double kRenderSupersampleWeight = 0.25;
constexpr long kGray8Min = 0L;
constexpr long kGray8Max = 255L;

gpu_apriltags::Mat3 RotationFromQuaternion(double w, double x, double y,
                                           double z) noexcept {
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (!(n > kQuatNormEps)) return gpu_apriltags::mat3_identity();
  w /= n;
  x /= n;
  y /= n;
  z /= n;
  return {
      1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
      2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
      2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
  };
}

void QuaternionFromRotation(const gpu_apriltags::Mat3& R, double& w, double& x,
                            double& y, double& z) noexcept {
  const double trace = R[0] + R[4] + R[8];
  if (trace > 0.0) {
    const double s = 0.5 / std::sqrt(trace + 1.0);
    w = 0.25 / s;
    x = (R[7] - R[5]) * s;
    y = (R[2] - R[6]) * s;
    z = (R[3] - R[1]) * s;
  } else if (R[0] > R[4] && R[0] > R[8]) {
    const double s = 2.0 * std::sqrt(1.0 + R[0] - R[4] - R[8]);
    w = (R[7] - R[5]) / s;
    x = 0.25 * s;
    y = (R[1] + R[3]) / s;
    z = (R[2] + R[6]) / s;
  } else if (R[4] > R[8]) {
    const double s = 2.0 * std::sqrt(1.0 + R[4] - R[0] - R[8]);
    w = (R[2] - R[6]) / s;
    x = (R[1] + R[3]) / s;
    y = 0.25 * s;
    z = (R[5] + R[7]) / s;
  } else {
    const double s = 2.0 * std::sqrt(1.0 + R[8] - R[0] - R[4]);
    w = (R[3] - R[1]) / s;
    x = (R[2] + R[6]) / s;
    y = (R[5] + R[7]) / s;
    z = 0.25 * s;
  }
  if (w < 0.0) {
    w = -w;
    x = -x;
    y = -y;
    z = -z;
  }
}

gpu_apriltags::Mat3 Rx(double a) noexcept {
  const double c = std::cos(a), s = std::sin(a);
  return {1, 0, 0, 0, c, -s, 0, s, c};
}
gpu_apriltags::Mat3 Ry(double a) noexcept {
  const double c = std::cos(a), s = std::sin(a);
  return {c, 0, s, 0, 1, 0, -s, 0, c};
}
gpu_apriltags::Mat3 Rz(double a) noexcept {
  const double c = std::cos(a), s = std::sin(a);
  return {c, -s, 0, s, c, 0, 0, 0, 1};
}

// Builds the (total_width x total_width) binary pattern grid for a tag id
// (0 = black, 1 = white) in standard AprilTag coordinates (u=col right, v=row down).
std::vector<uint8_t> BuildTagGrid(const gpu_apriltags::TagFamilySpec& spec,
                                  int32_t tag_id) {
  const int tw = static_cast<int>(spec.total_width);
  const int wb = static_cast<int>(spec.width_at_border);
  const int border_start = (tw - wb) / 2;
  std::vector<uint8_t> grid(static_cast<size_t>(tw * tw), 1u);

  const uint8_t outer_val = spec.reversed_border ? 0u : 1u;
  const uint8_t border_val = spec.reversed_border ? 1u : 0u;
  std::fill(grid.begin(), grid.end(), outer_val);

  for (int y = 0; y < wb; ++y) {
    for (int x = 0; x < wb; ++x) {
      if (x == 0 || y == 0 || x == wb - 1 || y == wb - 1) {
        grid[static_cast<size_t>((border_start + y) * tw + (border_start + x))] =
            border_val;
      }
    }
  }

  if (tag_id >= 0 && static_cast<size_t>(tag_id) < spec.codes.size()) {
    const uint64_t code = spec.codes[static_cast<size_t>(tag_id)];
    const uint32_t nbits = spec.nbits;
    for (uint32_t i = 0; i < nbits; ++i) {
      const uint8_t bit = static_cast<uint8_t>((code >> (nbits - 1u - i)) & 1ULL);
      const int bx = border_start + static_cast<int>(spec.bit_x[i]);
      const int by = border_start + static_cast<int>(spec.bit_y[i]);
      if (bx >= 0 && bx < tw && by >= 0 && by < tw) {
        grid[static_cast<size_t>(by * tw + bx)] = bit;
      }
    }
  }
  return grid;
}

}  // namespace

gpu_apriltags::SE3 CameraExtrinsics::ToRobotFromCamera() const noexcept {
  const gpu_apriltags::Mat3 R_mount =
      gpu_apriltags::mat3_mul(Rz(yaw_rad),
                              gpu_apriltags::mat3_mul(Ry(pitch_rad), Rx(roll_rad)));
  gpu_apriltags::SE3 T;
  T.R = gpu_apriltags::mat3_mul(R_mount, kRotationNwuFromOptical);
  T.t = {x_m, y_m, z_m};
  return T;
}

CameraExtrinsics CameraExtrinsics::FromXyzYprDeg(double x, double y, double z,
                                                 double yaw_deg,
                                                 double pitch_deg,
                                                 double roll_deg) noexcept {
  return CameraExtrinsics{x, y, z, roll_deg * kDegToRad, pitch_deg * kDegToRad,
                          yaw_deg * kDegToRad};
}

bool IsValidExtrinsics(const CameraExtrinsics& e) noexcept {
  return std::isfinite(e.x_m) && std::isfinite(e.y_m) && std::isfinite(e.z_m) &&
         std::isfinite(e.roll_rad) && std::isfinite(e.pitch_rad) &&
         std::isfinite(e.yaw_rad) &&
         std::abs(e.x_m) <= kMaxExtrinsicsTranslationM &&
         std::abs(e.y_m) <= kMaxExtrinsicsTranslationM &&
         std::abs(e.z_m) <= kMaxExtrinsicsTranslationM;
}

bool HasValidExtrinsics(const std::optional<CameraExtrinsics>& e) noexcept {
  return e.has_value() && IsValidExtrinsics(*e);
}

Pose3d Pose3d::FromSE3(const gpu_apriltags::SE3& T) noexcept {
  Pose3d p;
  p.x_m = T.t[0];
  p.y_m = T.t[1];
  p.z_m = T.t[2];
  QuaternionFromRotation(T.R, p.qw, p.qx, p.qy, p.qz);
  return p;
}

gpu_apriltags::SE3 Pose3d::ToSE3() const noexcept {
  gpu_apriltags::SE3 T;
  T.R = RotationFromQuaternion(qw, qx, qy, qz);
  T.t = {x_m, y_m, z_m};
  return T;
}

Pose2d Pose3d::ToPose2d() const noexcept {
  const auto T = ToSE3();
  return Pose2d{x_m, y_m, std::atan2(T.R[3], T.R[0])};
}

gpu_apriltags::SE3 MakeFieldRobotPose(double x_m, double y_m, double yaw_rad,
                                      double z_m) noexcept {
  gpu_apriltags::SE3 T;
  T.R = Rz(yaw_rad);
  T.t = {x_m, y_m, z_m};
  return T;
}

gpu_apriltags::Mat3 WpilibTagFromAprilTagFrame() noexcept {
  // Columns are images of AprilTag (+X right, +Y down, +Z into tag)
  // in WPILib tag frame (+X out of face, +Y left looking out = right from front, +Z up).
  return {
      0.0,  0.0, -1.0,
      1.0,  0.0,  0.0,
      0.0, -1.0,  0.0,
  };
}

bool ParseFieldOriginConvention(std::string_view text,
                                FieldOriginConvention* out) noexcept {
  if (!out) return false;
  if (text == "field_center") {
    *out = FieldOriginConvention::kFieldCenter2027;
    return true;
  }
  if (text == "blue_wall") {
    *out = FieldOriginConvention::kBlueWallLegacy;
    return true;
  }
  return false;
}

bool FieldImageSpec::valid() const noexcept {
  return !path.empty() && left_px >= 0 && top_px >= 0 && right_px > left_px &&
         bottom_px > top_px;
}

double FieldLayout::min_x_m() const noexcept {
  return (origin_convention == FieldOriginConvention::kFieldCenter2027)
             ? (-0.5 * length_m)
             : 0.0;
}

double FieldLayout::max_x_m() const noexcept {
  return (origin_convention == FieldOriginConvention::kFieldCenter2027)
             ? (0.5 * length_m)
             : length_m;
}

double FieldLayout::min_y_m() const noexcept {
  return (origin_convention == FieldOriginConvention::kFieldCenter2027)
             ? (-0.5 * width_m)
             : 0.0;
}

double FieldLayout::max_y_m() const noexcept {
  return (origin_convention == FieldOriginConvention::kFieldCenter2027)
             ? (0.5 * width_m)
             : width_m;
}

bool FieldLayout::IsPointInsideField(double x_m, double y_m,
                                     double margin_m) const noexcept {
  if (!std::isfinite(x_m) || !std::isfinite(y_m) || !std::isfinite(margin_m) ||
      !std::isfinite(length_m) || !std::isfinite(width_m)) {
    return false;
  }
  if (length_m <= 0.0 || width_m <= 0.0) {
    return true;
  }
  const double eff_margin_m = std::max(0.0, margin_m);
  return x_m >= (min_x_m() - eff_margin_m) &&
         x_m <= (max_x_m() + eff_margin_m) &&
         y_m >= (min_y_m() - eff_margin_m) &&
         y_m <= (max_y_m() + eff_margin_m);
}

const FieldTag* FieldLayout::FindTag(int32_t id) const noexcept {
  for (const auto& t : tags) {
    if (t.id == id) return &t;
  }
  return nullptr;
}

std::string FieldLayout::layout_sha256() const {
  auto clean_zero = [](double v) noexcept -> double {
    if (!std::isfinite(v)) return 0.0;
    return (v == 0.0) ? 0.0 : v;
  };
  auto append_f = [&](Sha256State& st, double v) {
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.9f", clean_zero(v));
    if (n > 0) {
      st.Update(reinterpret_cast<const uint8_t*>(buf),
                static_cast<size_t>(std::min<int>(n, sizeof(buf) - 1)));
    }
  };

  struct CanonicalTag {
    int32_t id;
    double size;
    double x;
    double y;
    double z;
    double qw;
    double qx;
    double qy;
    double qz;
  };
  std::vector<CanonicalTag> sorted;
  sorted.reserve(tags.size());
  for (const auto& t : tags) {
    double qw = t.wpi_pose.qw;
    double qx = t.wpi_pose.qx;
    double qy = t.wpi_pose.qy;
    double qz = t.wpi_pose.qz;
    const double qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (std::isfinite(qn) && qn > kQuatNormEps) {
      qw /= qn;
      qx /= qn;
      qy /= qn;
      qz /= qn;
      // Canonicalize double-cover sign (q == -q).
      const double first_nonzero =
          (std::abs(qw) > kQuatNormEps)   ? qw
          : (std::abs(qx) > kQuatNormEps) ? qx
          : (std::abs(qy) > kQuatNormEps) ? qy
                                          : qz;
      if (first_nonzero < 0.0) {
        qw = -qw;
        qx = -qx;
        qy = -qy;
        qz = -qz;
      }
    } else {
      qw = 1.0;
      qx = 0.0;
      qy = 0.0;
      qz = 0.0;
    }
    sorted.push_back(CanonicalTag{
        t.id,
        clean_zero(t.tag_size_m),
        clean_zero(t.wpi_pose.x_m),
        clean_zero(t.wpi_pose.y_m),
        clean_zero(t.wpi_pose.z_m),
        clean_zero(qw),
        clean_zero(qx),
        clean_zero(qy),
        clean_zero(qz),
    });
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const CanonicalTag& a, const CanonicalTag& b) {
              if (a.id != b.id) return a.id < b.id;
              if (a.size != b.size) return a.size < b.size;
              if (a.x != b.x) return a.x < b.x;
              if (a.y != b.y) return a.y < b.y;
              if (a.z != b.z) return a.z < b.z;
              if (a.qw != b.qw) return a.qw < b.qw;
              if (a.qx != b.qx) return a.qx < b.qx;
              if (a.qy != b.qy) return a.qy < b.qy;
              return a.qz < b.qz;
            });

  Sha256State st;
  st.Update("talos.vision.field_layout.v1\n");
  append_f(st, length_m);
  st.Update(",");
  append_f(st, width_m);
  st.Update(",");
  const std::string count_str = std::to_string(sorted.size()) + "\n";
  st.Update(count_str);
  for (const auto& t : sorted) {
    st.Update(std::to_string(t.id));
    st.Update(":");
    append_f(st, t.size);
    st.Update(":");
    append_f(st, t.x);
    st.Update(",");
    append_f(st, t.y);
    st.Update(",");
    append_f(st, t.z);
    st.Update(":");
    append_f(st, t.qw);
    st.Update(",");
    append_f(st, t.qx);
    st.Update(",");
    append_f(st, t.qy);
    st.Update(",");
    append_f(st, t.qz);
    st.Update("\n");
  }

  const auto digest = st.Finalize();
  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex(kSha256HexLength, '0');
  for (size_t i = 0; i < kSha256DigestBytes; ++i) {
    hex[i * 2 + 0] = kHex[(digest[i] >> 4) & 0x0Fu];
    hex[i * 2 + 1] = kHex[digest[i] & 0x0Fu];
  }
  return hex;
}

std::string FieldLayout::layout_hash_short() const {
  return layout_sha256().substr(0, kLayoutHashShortChars);
}

bool LoadFieldLayoutFromJson(std::string_view json_text,
                             double default_tag_size_m, FieldLayout* out,
                             std::string* error) {
  if (!out) return false;
  *out = FieldLayout{};
  if (!std::isfinite(default_tag_size_m) || default_tag_size_m <= 0.0) {
    if (error) *error = "field layout: default_tag_size_m must be positive";
    return false;
  }

  nlohmann::json root;
  try {
    root = nlohmann::json::parse(json_text.begin(), json_text.end());
  } catch (const std::exception& e) {
    if (error) *error = std::string("field layout JSON parse error: ") + e.what();
    return false;
  }
  if (!root.is_object()) {
    if (error) *error = "field layout: root must be a JSON object";
    return false;
  }

  auto read_finite_double = [&](const nlohmann::json& obj, const char* key,
                                double* dst, const std::string& ctx) -> bool {
    if (!obj.contains(key)) {
      if (error) *error = "field layout: missing " + ctx + "." + key;
      return false;
    }
    const auto& v = obj[key];
    if (!v.is_number()) {
      if (error) *error = "field layout: " + ctx + "." + key + " must be a number";
      return false;
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
      if (error) {
        *error = "field layout: " + ctx + "." + key + " must be finite";
      }
      return false;
    }
    *dst = d;
    return true;
  };

  try {
    FieldLayout parsed;
    if (root.contains("name")) {
      if (!root["name"].is_string()) {
        if (error) *error = "field layout: 'name' must be a string";
        return false;
      }
      parsed.name = root["name"].get<std::string>();
    } else {
      parsed.name = "Unnamed Field";
    }

    auto parse_version_field = [&](const char* key, bool* found) -> bool {
      *found = false;
      if (!root.contains(key)) return true;
      const auto& v = root[key];
      if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s.empty()) {
          if (error) *error = std::string("field layout: '") + key + "' must be non-empty";
          return false;
        }
        parsed.layout_version = s;
        *found = true;
        return true;
      }
      if (v.is_number_integer()) {
        parsed.layout_version = std::to_string(v.get<int64_t>());
        *found = true;
        return true;
      }
      if (error) {
        *error = std::string("field layout: '") + key + "' must be a string or integer";
      }
      return false;
    };
    bool has_version = false;
    if (!parse_version_field("layout_version", &has_version)) return false;
    if (!has_version) {
      if (!parse_version_field("version", &has_version)) return false;
    }
    parsed.default_tag_size_m = default_tag_size_m;

    const nlohmann::json* dims = nullptr;
    const char* dims_key = nullptr;
    if (root.contains("field-dimensions")) {
      if (!root["field-dimensions"].is_object()) {
        if (error) *error = "field layout: 'field-dimensions' must be an object";
        return false;
      }
      dims = &root["field-dimensions"];
      dims_key = "field-dimensions";
    } else if (root.contains("field")) {
      if (!root["field"].is_object()) {
        if (error) *error = "field layout: 'field' must be an object";
        return false;
      }
      dims = &root["field"];
      dims_key = "field";
    }
    if (dims != nullptr) {
      if (dims->contains("length")) {
        if (!read_finite_double(*dims, "length", &parsed.length_m, dims_key) ||
            !(parsed.length_m > 0.0)) {
          if (error && error->empty()) {
            *error = std::string("field layout: ") + dims_key +
                     ".length must be positive";
          }
          return false;
        }
      }
      if (dims->contains("width")) {
        if (!read_finite_double(*dims, "width", &parsed.width_m, dims_key) ||
            !(parsed.width_m > 0.0)) {
          if (error && error->empty()) {
            *error = std::string("field layout: ") + dims_key +
                     ".width must be positive";
          }
          return false;
        }
      }
    }

    auto read_i32_px = [&](const nlohmann::json& obj, const char* key,
                           int32_t* dst, const std::string& ctx) -> bool {
      if (!obj.contains(key)) {
        if (error) *error = "field layout: missing " + ctx + "." + key;
        return false;
      }
      const auto& v = obj[key];
      if (!v.is_number_integer()) {
        if (error) {
          *error = "field layout: " + ctx + "." + key + " must be an integer";
        }
        return false;
      }
      if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
          if (error) {
            *error = "field layout: " + ctx + "." + key + " out of valid range";
          }
          return false;
        }
        *dst = static_cast<int32_t>(u);
        return true;
      }
      const int64_t s = v.get<int64_t>();
      if (s < std::numeric_limits<int32_t>::min() ||
          s > std::numeric_limits<int32_t>::max()) {
        if (error) {
          *error = "field layout: " + ctx + "." + key + " out of valid range";
        }
        return false;
      }
      *dst = static_cast<int32_t>(s);
      return true;
    };

    if (root.contains("field-image")) {
      const auto& fi = root["field-image"];
      if (!fi.is_object()) {
        if (error) *error = "field layout: 'field-image' must be an object";
        return false;
      }
      if (!fi.contains("path") || !fi["path"].is_string()) {
        if (error) {
          *error = "field layout: 'field-image.path' must be a string";
        }
        return false;
      }
      FieldImageSpec spec;
      spec.path = fi["path"].get<std::string>();
      if (spec.path.empty()) {
        if (error) {
          *error = "field layout: 'field-image.path' must be non-empty";
        }
        return false;
      }
      if (!read_i32_px(fi, "top", &spec.top_px, "field-image") ||
          !read_i32_px(fi, "left", &spec.left_px, "field-image") ||
          !read_i32_px(fi, "bottom", &spec.bottom_px, "field-image") ||
          !read_i32_px(fi, "right", &spec.right_px, "field-image")) {
        return false;
      }
      if (!spec.valid()) {
        if (error) {
          *error =
              "field layout: invalid 'field-image' crop bounds "
              "(require left >= 0, top >= 0, right > left, bottom > top)";
        }
        return false;
      }
      parsed.field_image = std::move(spec);
    }

    bool has_explicit_origin = false;
    if (root.contains("origin")) {
      if (!root["origin"].is_string()) {
        if (error) *error = "field layout: 'origin' must be a string";
        return false;
      }
      const std::string origin_str = root["origin"].get<std::string>();
      if (!ParseFieldOriginConvention(origin_str, &parsed.origin_convention)) {
        if (error) {
          *error = "field layout: unknown 'origin' value '" + origin_str +
                   "' (expected 'field_center' or 'blue_wall')";
        }
        return false;
      }
      has_explicit_origin = true;
    }

    const nlohmann::json* arr = nullptr;
    if (root.contains("field-tags")) {
      if (!root["field-tags"].is_array()) {
        if (error) *error = "field layout: 'field-tags' must be an array";
        return false;
      }
      arr = &root["field-tags"];
    } else if (root.contains("tags")) {
      if (!root["tags"].is_array()) {
        if (error) *error = "field layout: 'tags' must be an array";
        return false;
      }
      arr = &root["tags"];
    }
    if (!arr || arr->empty()) {
      if (error) *error = "field layout: missing non-empty 'field-tags' or 'tags' array";
      return false;
    }

    const auto R_wpi_at = WpilibTagFromAprilTagFrame();
    std::unordered_set<int32_t> seen_ids;
    seen_ids.reserve(arr->size());
    parsed.tags.reserve(arr->size());

    for (size_t idx = 0; idx < arr->size(); ++idx) {
      const auto& item = (*arr)[idx];
      const std::string tag_ctx = "tag[" + std::to_string(idx) + "]";
      if (!item.is_object() || !item.contains("ID") || !item.contains("pose")) {
        if (error) *error = "field layout: malformed " + tag_ctx + " entry";
        return false;
      }
      const auto& id_json = item["ID"];
      if (!id_json.is_number_integer()) {
        if (error) *error = "field layout: " + tag_ctx + ".ID must be an integer";
        return false;
      }
      const int64_t id_raw = id_json.get<int64_t>();
      if (id_raw < 0 || id_raw > std::numeric_limits<int32_t>::max()) {
        if (error) *error = "field layout: " + tag_ctx + ".ID out of valid range";
        return false;
      }
      const int32_t id = static_cast<int32_t>(id_raw);
      if (!seen_ids.insert(id).second) {
        if (error) {
          *error = "field layout: duplicate AprilTag ID " + std::to_string(id);
        }
        return false;
      }

      const auto& pose = item["pose"];
      if (!pose.is_object() || !pose.contains("translation") ||
          !pose["translation"].is_object() || !pose.contains("rotation") ||
          !pose["rotation"].is_object() ||
          !pose["rotation"].contains("quaternion") ||
          !pose["rotation"]["quaternion"].is_object()) {
        if (error) {
          *error = "field layout: malformed pose/translation/quaternion on tag " +
                   std::to_string(id);
        }
        return false;
      }
      const auto& tr = pose["translation"];
      const auto& q = pose["rotation"]["quaternion"];
      const std::string id_ctx = "tag " + std::to_string(id);

      Pose3d wpi_pose;
      if (!read_finite_double(tr, "x", &wpi_pose.x_m, id_ctx + ".translation") ||
          !read_finite_double(tr, "y", &wpi_pose.y_m, id_ctx + ".translation") ||
          !read_finite_double(tr, "z", &wpi_pose.z_m, id_ctx + ".translation") ||
          !read_finite_double(q, "W", &wpi_pose.qw, id_ctx + ".quaternion") ||
          !read_finite_double(q, "X", &wpi_pose.qx, id_ctx + ".quaternion") ||
          !read_finite_double(q, "Y", &wpi_pose.qy, id_ctx + ".quaternion") ||
          !read_finite_double(q, "Z", &wpi_pose.qz, id_ctx + ".quaternion")) {
        return false;
      }

      const double qn = std::sqrt(wpi_pose.qw * wpi_pose.qw +
                                  wpi_pose.qx * wpi_pose.qx +
                                  wpi_pose.qy * wpi_pose.qy +
                                  wpi_pose.qz * wpi_pose.qz);
      if (!std::isfinite(qn) || qn < kLayoutJsonQuatMinNorm) {
        if (error) {
          *error = "field layout: invalid/zero-norm quaternion on tag " +
                   std::to_string(id);
        }
        return false;
      }

      double size_m = default_tag_size_m;
      if (item.contains("size")) {
        if (!read_finite_double(item, "size", &size_m, id_ctx) ||
            !(size_m > 0.0)) {
          if (error && error->empty()) {
            *error = "field layout: " + id_ctx + ".size must be positive";
          }
          return false;
        }
      }

      const gpu_apriltags::SE3 T_field_wpi = wpi_pose.ToSE3();
      gpu_apriltags::SE3 T_field_at;
      T_field_at.R = gpu_apriltags::mat3_mul(T_field_wpi.R, R_wpi_at);
      T_field_at.t = T_field_wpi.t;

      FieldTag ft;
      ft.id = id;
      ft.tag_size_m = size_m;
      ft.wpi_pose = wpi_pose;
      ft.T_field_tag_at = T_field_at;
      parsed.tags.push_back(ft);
      parsed.solver_layout.add_tag(id, T_field_at, size_m);
    }

    if (!has_explicit_origin) {
      bool has_negative_coord = false;
      bool exceeds_half_extent = false;
      const double half_length_m = 0.5 * parsed.length_m;
      const double half_width_m = 0.5 * parsed.width_m;
      for (const auto& ft : parsed.tags) {
        if (ft.wpi_pose.x_m < -kOriginInferEpsM ||
            ft.wpi_pose.y_m < -kOriginInferEpsM) {
          has_negative_coord = true;
          break;
        }
        if (ft.wpi_pose.x_m > half_length_m + kOriginInferEpsM ||
            ft.wpi_pose.y_m > half_width_m + kOriginInferEpsM) {
          exceeds_half_extent = true;
        }
      }
      if (has_negative_coord) {
        parsed.origin_convention = FieldOriginConvention::kFieldCenter2027;
      } else if (exceeds_half_extent) {
        parsed.origin_convention = FieldOriginConvention::kBlueWallLegacy;
      } else {
        parsed.origin_convention = FieldOriginConvention::kFieldCenter2027;
      }
    }

    *out = std::move(parsed);
    return true;
  } catch (const nlohmann::json::exception& e) {
    if (error) *error = std::string("field layout JSON error: ") + e.what();
    return false;
  }
}

bool LoadFieldLayoutFromFile(const std::string& path,
                             double default_tag_size_m, FieldLayout* out,
                             std::string* error) {
  constexpr size_t kMaxFieldLayoutFileBytes = 8u * 1024u * 1024u;
  constexpr size_t kReadChunkBytes = 16384u;

#if defined(_WIN32)
  const std::filesystem::path fs_path(
      std::u8string_view(reinterpret_cast<const char8_t*>(path.data()),
                         path.size()));
  HANDLE handle = ::CreateFileW(
      fs_path.c_str(), GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    if (error) *error = "field layout: failed to open " + path;
    return false;
  }
  struct HandleGuard {
    HANDLE h;
    ~HandleGuard() {
      if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
    }
  } handle_guard{handle};

  if (::GetFileType(handle) != FILE_TYPE_DISK) {
    if (error) *error = "field layout: path is not a regular file: " + path;
    return false;
  }
  BY_HANDLE_FILE_INFORMATION info{};
  if (!::GetFileInformationByHandle(handle, &info) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
    if (error) *error = "field layout: path is not a regular file: " + path;
    return false;
  }
  LARGE_INTEGER file_size{};
  if (!::GetFileSizeEx(handle, &file_size) || file_size.QuadPart < 0 ||
      static_cast<uint64_t>(file_size.QuadPart) > kMaxFieldLayoutFileBytes) {
    if (error) {
      *error = "field layout: file exceeds maximum allowed size (8 MiB): " +
               path;
    }
    return false;
  }

  std::string content;
  content.reserve(static_cast<size_t>(file_size.QuadPart));
  char buf[kReadChunkBytes];
  while (true) {
    DWORD bytes_read = 0;
    if (!::ReadFile(handle, buf, static_cast<DWORD>(sizeof(buf)), &bytes_read,
                    nullptr)) {
      if (error) *error = "field layout: failed reading " + path;
      return false;
    }
    if (bytes_read == 0) break;
    if (content.size() + static_cast<size_t>(bytes_read) >
        kMaxFieldLayoutFileBytes) {
      if (error) {
        *error = "field layout: file exceeds maximum allowed size (8 MiB): " +
                 path;
      }
      return false;
    }
    content.append(buf, static_cast<size_t>(bytes_read));
  }
  return LoadFieldLayoutFromJson(content, default_tag_size_m, out, error);
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (error) *error = "field layout: failed to open " + path;
    return false;
  }
  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  } fd_guard{fd};

  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    if (error) *error = "field layout: path is not a regular file: " + path;
    return false;
  }
  if (st.st_size < 0 ||
      static_cast<uint64_t>(st.st_size) > kMaxFieldLayoutFileBytes) {
    if (error) {
      *error = "field layout: file exceeds maximum allowed size (8 MiB): " +
               path;
    }
    return false;
  }

  std::string content;
  content.reserve(static_cast<size_t>(st.st_size));
  char buf[kReadChunkBytes];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      if (error) *error = "field layout: failed reading " + path;
      return false;
    }
    if (n == 0) break;
    if (content.size() + static_cast<size_t>(n) > kMaxFieldLayoutFileBytes) {
      if (error) {
        *error = "field layout: file exceeds maximum allowed size (8 MiB): " +
                 path;
      }
      return false;
    }
    content.append(buf, static_cast<size_t>(n));
  }
  return LoadFieldLayoutFromJson(content, default_tag_size_m, out, error);
#endif
}

FieldLayout MakeDefaultDemoFieldLayout(double tag_size_m) {
  FieldLayout layout;
  layout.name = "Demo Arena (6 Tags)";
  layout.layout_version = "1";
  layout.length_m = kDefaultFieldLengthM;
  layout.width_m = kDefaultFieldWidthM;
  layout.default_tag_size_m = tag_size_m;
  layout.origin_convention = FieldOriginConvention::kBlueWallLegacy;

  struct Spec {
    int32_t id;
    double x, y, z, yaw_deg;
  };
  const std::array<Spec, 6> specs = {{
      {1, 6.0, 2.5, 0.90, 180.0},
      {2, 6.0, 4.0, 1.05, 180.0},
      {3, 6.0, 5.5, 0.90, 180.0},
      {4, 1.2, 5.8, 0.95, -45.0},
      {5, 1.2, 2.2, 0.95, 45.0},
      {6, 4.5, 6.8, 1.00, -110.0},
  }};
  const auto R_wpi_at = WpilibTagFromAprilTagFrame();
  for (const auto& s : specs) {
    const double rad = s.yaw_deg * kDegToRad;
    gpu_apriltags::SE3 T_field_wpi = MakeFieldRobotPose(s.x, s.y, rad, s.z);
    FieldTag ft;
    ft.id = s.id;
    ft.tag_size_m = tag_size_m;
    ft.wpi_pose = Pose3d::FromSE3(T_field_wpi);
    ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_field_wpi.R, R_wpi_at);
    ft.T_field_tag_at.t = T_field_wpi.t;
    layout.tags.push_back(ft);
    layout.solver_layout.add_tag(s.id, ft.T_field_tag_at, tag_size_m);
  }
  return layout;
}

std::vector<uint8_t> BuildAprilTagGrid(const gpu_apriltags::TagFamilySpec& spec,
                                       int32_t tag_id) {
  return BuildTagGrid(spec, tag_id);
}

std::vector<RenderedTagGroundTruth> ProjectFieldTags(
    const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
    const CameraExtrinsics& extrinsics,
    const gpu_apriltags::SE3& T_field_robot,
    const SyntheticRenderOptions& opts) {
  std::vector<RenderedTagGroundTruth> out;
  if (camera.width <= 0 || camera.height <= 0 || camera.fx <= 0.0 ||
      camera.fy <= 0.0) {
    return out;
  }
  const int W = camera.width;
  const int H = camera.height;
  const auto T_field_cam = T_field_robot.compose(extrinsics.ToRobotFromCamera());
  const auto T_cam_field = T_field_cam.inverse();

  for (const auto& tag : layout.tags) {
    if (opts.visible_tag_mask.has_value()) {
      if (tag.id < 1 || tag.id > kMaxVisibilityMaskTagId ||
          ((*opts.visible_tag_mask >> static_cast<unsigned>(tag.id - 1)) &
           1ULL) == 0ULL) {
        continue;
      }
    }
    const auto T_cam_at = T_cam_field.compose(tag.T_field_tag_at);
    const double z = T_cam_at.t[2];
    const double range = gpu_apriltags::vec3_norm(T_cam_at.t);
    if (z <= opts.min_range_m || range < opts.min_range_m ||
        range > opts.max_range_m) {
      continue;
    }
    const gpu_apriltags::Vec3 tag_z_in_cam = {T_cam_at.R[2], T_cam_at.R[5],
                                              T_cam_at.R[8]};
    const gpu_apriltags::Vec3 ray_dir =
        gpu_apriltags::vec3_scale(T_cam_at.t, 1.0 / range);
    const double facing = gpu_apriltags::vec3_dot(tag_z_in_cam, ray_dir);
    if (facing < opts.min_facing_cos) continue;

    const auto obj_corners = gpu_apriltags::tag_object_corners(tag.tag_size_m);
    std::array<std::array<double, 2>, 4> img_corners{};
    bool all_in = true;
    for (int i = 0; i < 4; ++i) {
      const auto p_cam = T_cam_at.transform_point(obj_corners[i]);
      if (p_cam[2] <= kRenderMinCornerDepthM) {
        all_in = false;
        break;
      }
      const auto proj = camera.project(p_cam);
      if (!proj.valid || proj.u < kRenderImageMarginPx ||
          proj.u >= static_cast<double>(W) - kRenderImageMarginPx ||
          proj.v < kRenderImageMarginPx ||
          proj.v >= static_cast<double>(H) - kRenderImageMarginPx) {
        all_in = false;
        break;
      }
      img_corners[i] = {proj.u, proj.v};
    }
    if (!all_in) continue;

    double min_edge = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
      const int j = (i + 1) % 4;
      const double dx = img_corners[j][0] - img_corners[i][0];
      const double dy = img_corners[j][1] - img_corners[i][1];
      min_edge = std::min(min_edge, std::hypot(dx, dy));
    }
    if (min_edge < opts.min_tag_edge_px) continue;

    out.push_back(RenderedTagGroundTruth{tag.id, img_corners, range});
  }
  return out;
}

namespace {

// Fast half-resolution Z-buffered 3D perspective FRC field renderer.
// Draws venue backdrop, perspective carpet + field tape markings, perimeter
// alliance walls & side guardrails, plus 3D interior structures (Hubs, Trench
// arches, and mounting panels) derived automatically from FieldLayout tags.
// Keeps grays in a moderate [32..166] band so full-resolution 1x1 AprilTags
// (black=22, white=238) drawn on top retain maximum detection contrast.
struct FieldQuad3D {
  std::array<gpu_apriltags::Vec3, 4> pts;  // World BL, BR, TR, TL
  gpu_apriltags::Vec3 normal{};
  float u_offset_m{0.0f};
  float u_len_m{1.0f};
  float z_bot_m{0.0f};
  float z_top_m{1.0f};
  uint8_t base_gray{100};
  uint8_t kind{0};  // 0=hub/solid, 1=alliance_wall, 2=guardrail, 3=trench, 4=cap
  bool double_sided{false};
};

uint8_t ShadeWallPixel(uint8_t kind, uint8_t base_gray, float u_m, float z_m,
                       float z_bot_m, float z_top_m, float u_len_m,
                       float depth_m) noexcept {
  int v = static_cast<int>(base_gray);
  const float h = std::max(0.01f, z_top_m - z_bot_m);
  const float u_local = u_m;
  if (kind == 1) {
    // Alliance wall: dark baseboard, solid driver station wall with vertical
    // bay dividers, upper polycarbonate glass, and top steel rail.
    const float bay_rem = std::fmod(std::abs(u_local), 1.85f);
    const bool is_post = (bay_rem < 0.055f || bay_rem > 1.795f);
    if (z_m < 0.12f) {
      v = 56;
    } else if (z_m < 1.05f) {
      v = is_post ? 62 : v;
      if (std::abs(z_m - 0.52f) < 0.025f) v -= 14;
    } else if (z_m < 1.88f) {
      v = is_post ? 66 : (v + 30);
      if (z_m > 1.05f && z_m < 1.11f) v = 64;  // sill bar
    } else {
      v = 60;  // top steel header
    }
  } else if (kind == 2) {
    // Side guardrail: dark kickplate, lower solid rail, clear polycarbonate,
    // top rail, and vertical stanchion posts every 2.0 m.
    const float post_rem = std::fmod(std::abs(u_local), 2.0f);
    const bool is_post = (post_rem < 0.05f || post_rem > 1.95f);
    if (z_m < 0.10f) {
      v = 54;
    } else if (z_m < 0.50f) {
      v = is_post ? 62 : v;
    } else if (z_m < 0.98f) {
      v = is_post ? 68 : (v + 30);
      if (z_m < 0.55f) v = 64;
    } else {
      v = 62;
    }
  } else if (kind == 0) {
    // Hub / structural tower face: bumper skirt, corner posts, panel seam,
    // and brighter upper rim collar.
    const bool edge_post = (u_local < 0.055f || u_local > u_len_m - 0.055f);
    if (z_m < z_bot_m + 0.26f) {
      v -= 26;
    } else if (z_m > z_top_m - 0.05f) {
      v -= 22;
    } else if (z_m > z_top_m - 0.16f) {
      v += 24;
    } else if (std::abs(z_m - (z_bot_m + 0.68f)) < 0.022f) {
      v -= 16;
    }
    if (edge_post) v -= 16;
    // Slight vertical gradient for natural overhead arena lighting.
    v += static_cast<int>(10.0f * ((z_m - z_bot_m) / h - 0.5f));
  } else if (kind == 3) {
    // Trench crossbar / support pillar: structural aluminum framing look.
    if (z_m < z_bot_m + 0.05f || z_m > z_top_m - 0.05f) {
      v -= 20;
    } else if (u_local < 0.045f || u_local > u_len_m - 0.045f) {
      v -= 16;
    }
  }
  // Subtle depth fog beyond 12 m for natural spatial depth cues.
  if (depth_m > 10.0f) {
    const float fog = std::clamp((depth_m - 10.0f) * 0.028f, 0.0f, 0.42f);
    v = static_cast<int>(static_cast<float>(v) * (1.0f - fog) + 64.0f * fog);
  }
  return static_cast<uint8_t>(std::clamp(v, 32, 166));
}

uint8_t DirectionalFaceGray(const gpu_apriltags::Vec3& n,
                            int base_ambient = 94) noexcept {
  // Overhead slightly angled arena light so adjacent cube faces contrast crisply.
  const double dot =
      n[0] * 0.38 + n[1] * 0.24 + n[2] * 0.89;
  const int v = base_ambient + static_cast<int>(std::lround(dot * 24.0));
  return static_cast<uint8_t>(std::clamp(v, 68, 128));
}

void AppendSegmentedWall(std::vector<FieldQuad3D>& quads, double x0, double y0,
                         double x1, double y1, double z_bot, double z_top,
                         const gpu_apriltags::Vec3& normal, uint8_t base_gray,
                         uint8_t kind, double max_seg_m = 2.0) {
  const double len = std::hypot(x1 - x0, y1 - y0);
  if (len < 1e-4) return;
  const int segs = std::max(1, static_cast<int>(std::ceil(len / max_seg_m)));
  for (int s = 0; s < segs; ++s) {
    const double t0 = static_cast<double>(s) / static_cast<double>(segs);
    const double t1 = static_cast<double>(s + 1) / static_cast<double>(segs);
    const double sx0 = x0 + (x1 - x0) * t0;
    const double sy0 = y0 + (y1 - y0) * t0;
    const double sx1 = x0 + (x1 - x0) * t1;
    const double sy1 = y0 + (y1 - y0) * t1;
    FieldQuad3D q;
    q.pts = {{
        {sx0, sy0, z_bot},
        {sx1, sy1, z_bot},
        {sx1, sy1, z_top},
        {sx0, sy0, z_top},
    }};
    q.normal = normal;
    q.u_offset_m = static_cast<float>(len * t0);
    q.u_len_m = static_cast<float>(len * (t1 - t0));
    q.z_bot_m = static_cast<float>(z_bot);
    q.z_top_m = static_cast<float>(z_top);
    q.base_gray = base_gray;
    q.kind = kind;
    quads.push_back(q);
  }
}

void AppendBoxPrisms(std::vector<FieldQuad3D>& quads, double x0, double x1,
                     double y0, double y1, double z0, double z1,
                     uint8_t kind, bool include_top_cap,
                     bool include_bottom_cap = false) {
  if (x1 <= x0 || y1 <= y0 || z1 <= z0) return;
  const auto add_face = [&](gpu_apriltags::Vec3 p0, gpu_apriltags::Vec3 p1,
                            gpu_apriltags::Vec3 p2, gpu_apriltags::Vec3 p3,
                            gpu_apriltags::Vec3 n, uint8_t face_kind) {
    FieldQuad3D q;
    q.pts = {{p0, p1, p2, p3}};
    q.normal = n;
    q.u_offset_m = 0.0f;
    q.u_len_m = static_cast<float>(std::hypot(p1[0] - p0[0], p1[1] - p0[1]));
    q.z_bot_m = static_cast<float>(z0);
    q.z_top_m = static_cast<float>(z1);
    q.base_gray = DirectionalFaceGray(n, face_kind == 4 ? 72 : 98);
    q.kind = face_kind;
    quads.push_back(q);
  };
  // -X face
  add_face({x0, y1, z0}, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1},
           {-1.0, 0.0, 0.0}, kind);
  // +X face
  add_face({x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {x1, y0, z1},
           {1.0, 0.0, 0.0}, kind);
  // -Y face
  add_face({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1},
           {0.0, -1.0, 0.0}, kind);
  // +Y face
  add_face({x1, y1, z0}, {x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1},
           {0.0, 1.0, 0.0}, kind);
  if (include_top_cap) {
    add_face({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
             {0.0, 0.0, 1.0}, 4);
  }
  if (include_bottom_cap) {
    add_face({x0, y1, z0}, {x1, y1, z0}, {x1, y0, z0}, {x0, y0, z0},
             {0.0, 0.0, -1.0}, 4);
  }
}

void BuildFieldSceneQuads(const FieldLayout& layout,
                          std::vector<FieldQuad3D>& quads) {
  quads.clear();
  const double min_x = layout.min_x_m();
  const double max_x = layout.max_x_m();
  const double min_y = layout.min_y_m();
  const double max_y = layout.max_y_m();
  if (!(max_x > min_x && max_y > min_y)) return;

  // 1. Perimeter Alliance Walls (x = min_x facing +X, x = max_x facing -X)
  //    inset 0.015 m outward so perimeter AprilTags sit cleanly inside the field.
  constexpr double kWallBacksetM = 0.015;
  AppendSegmentedWall(quads, min_x - kWallBacksetM, min_y,
                      min_x - kWallBacksetM, max_y, 0.0, 1.95, {1.0, 0.0, 0.0},
                      108, 1, 2.0);
  AppendSegmentedWall(quads, max_x + kWallBacksetM, max_y,
                      max_x + kWallBacksetM, min_y, 0.0, 1.95, {-1.0, 0.0, 0.0},
                      100, 1, 2.0);
  // 2. Perimeter Side Guardrails (y = min_y facing +Y, y = max_y facing -Y)
  AppendSegmentedWall(quads, min_x, min_y - kWallBacksetM, max_x,
                      min_y - kWallBacksetM, 0.0, 1.05, {0.0, 1.0, 0.0}, 98, 2,
                      2.0);
  AppendSegmentedWall(quads, max_x, max_y + kWallBacksetM, min_x,
                      max_y + kWallBacksetM, 0.0, 1.05, {0.0, -1.0, 0.0}, 94, 2,
                      2.0);

  // 3. Automatically cluster interior AprilTags into 3D field structures
  //    (Hubs, Trench Arches, or standalone mounting panels) so tags always sit
  //    flush on physically grounded structures across any FRC field layout.
  std::vector<const FieldTag*> interior;
  interior.reserve(layout.tags.size());
  for (const auto& t : layout.tags) {
    const double x = t.wpi_pose.x_m;
    const double y = t.wpi_pose.y_m;
    const bool near_perimeter = (x < min_x + 0.25 || x > max_x - 0.25 ||
                                 y < min_y + 0.25 || y > max_y - 0.25);
    if (!near_perimeter) interior.push_back(&t);
  }

  std::vector<bool> visited(interior.size(), false);
  for (size_t i = 0; i < interior.size(); ++i) {
    if (visited[i]) continue;
    std::vector<const FieldTag*> cluster;
    std::vector<size_t> queue = {i};
    visited[i] = true;
    while (!queue.empty()) {
      const size_t cur = queue.back();
      queue.pop_back();
      cluster.push_back(interior[cur]);
      for (size_t j = 0; j < interior.size(); ++j) {
        if (visited[j]) continue;
        const double d = std::hypot(
            interior[cur]->wpi_pose.x_m - interior[j]->wpi_pose.x_m,
            interior[cur]->wpi_pose.y_m - interior[j]->wpi_pose.y_m);
        if (d <= 1.45) {
          visited[j] = true;
          queue.push_back(j);
        }
      }
    }

    double cx_min = cluster[0]->wpi_pose.x_m;
    double cx_max = cx_min;
    double cy_min = cluster[0]->wpi_pose.y_m;
    double cy_max = cy_min;
    double cz_max = cluster[0]->wpi_pose.z_m;
    double cz_sum = 0.0;
    for (const auto* t : cluster) {
      cx_min = std::min(cx_min, t->wpi_pose.x_m);
      cx_max = std::max(cx_max, t->wpi_pose.x_m);
      cy_min = std::min(cy_min, t->wpi_pose.y_m);
      cy_max = std::max(cy_max, t->wpi_pose.y_m);
      cz_max = std::max(cz_max, t->wpi_pose.z_m);
      cz_sum += t->wpi_pose.z_m;
    }
    const double span_x = cx_max - cx_min;
    const double span_y = cy_max - cy_min;

    if (cluster.size() >= 4 && span_x >= 0.40 && span_y >= 0.40) {
      // Multi-face Hub / Tower (e.g. Blue Hub & Red Hub in 2026 REBUILT).
      constexpr double kHubInsetM = 0.018;
      AppendBoxPrisms(quads, cx_min + kHubInsetM, cx_max - kHubInsetM,
                      cy_min + kHubInsetM, cy_max - kHubInsetM, 0.0,
                      cz_max + 0.72, /*kind=*/0, /*include_top_cap=*/true);
    } else if (cluster.size() == 2 &&
               std::hypot(span_x, span_y) <= 0.30) {
      // Back-to-back thin barrier / Trench Arch (e.g. 2026 REBUILT trenches).
      const double mx = 0.5 * (cx_min + cx_max);
      const double my = 0.5 * (cy_min + cy_max);
      const double avg_z = cz_sum / static_cast<double>(cluster.size());
      const double z_top = avg_z + 0.30;
      const double z_beam_bot = std::max(0.52, avg_z - 0.30);
      const double ht = std::max(0.022, 0.5 * span_x - 0.012);
      const double hw = 0.62;
      if (span_x >= span_y) {
        // Crossbar spanning Y with open drive-through tunnel beneath, flanked
        // by two vertical support columns.
        AppendBoxPrisms(quads, mx - ht, mx + ht, my - hw, my + hw, z_beam_bot,
                        z_top, /*kind=*/3, /*include_top_cap=*/true,
                        /*include_bottom_cap=*/true);
        AppendBoxPrisms(quads, mx - ht - 0.03, mx + ht + 0.03, my - hw,
                        my - hw + 0.13, 0.0, z_top, /*kind=*/3, false);
        AppendBoxPrisms(quads, mx - ht - 0.03, mx + ht + 0.03, my + hw - 0.13,
                        my + hw, 0.0, z_top, /*kind=*/3, false);
      } else {
        const double hty = std::max(0.022, 0.5 * span_y - 0.012);
        AppendBoxPrisms(quads, mx - hw, mx + hw, my - hty, my + hty, z_beam_bot,
                        z_top, /*kind=*/3, /*include_top_cap=*/true,
                        /*include_bottom_cap=*/true);
        AppendBoxPrisms(quads, mx - hw, mx - hw + 0.13, my - hty - 0.03,
                        my + hty + 0.03, 0.0, z_top, /*kind=*/3, false);
        AppendBoxPrisms(quads, mx + hw - 0.13, mx + hw, my - hty - 0.03,
                        my + hty + 0.03, 0.0, z_top, /*kind=*/3, false);
      }
    } else {
      // Fallback: standing mounting panel behind each interior tag.
      for (const auto* t : cluster) {
        const auto T = t->wpi_pose.ToSE3();
        // WPILib tag +X points out of face; +Y is left along panel; +Z is up.
        const gpu_apriltags::Vec3 n = {T.R[0], T.R[3], T.R[6]};
        const gpu_apriltags::Vec3 tang = {T.R[1], T.R[4], T.R[7]};
        const double bx = T.t[0] - n[0] * 0.018;
        const double by = T.t[1] - n[1] * 0.018;
        constexpr double kHalfPanelW = 0.28;
        const double z_top = t->wpi_pose.z_m + 0.34;
        FieldQuad3D q;
        q.pts = {{
            {bx - tang[0] * kHalfPanelW, by - tang[1] * kHalfPanelW, 0.0},
            {bx + tang[0] * kHalfPanelW, by + tang[1] * kHalfPanelW, 0.0},
            {bx + tang[0] * kHalfPanelW, by + tang[1] * kHalfPanelW, z_top},
            {bx - tang[0] * kHalfPanelW, by - tang[1] * kHalfPanelW, z_top},
        }};
        q.normal = n;
        q.u_offset_m = 0.0f;
        q.u_len_m = static_cast<float>(2.0 * kHalfPanelW);
        q.z_bot_m = 0.0f;
        q.z_top_m = static_cast<float>(z_top);
        q.base_gray = DirectionalFaceGray(n, 98);
        q.kind = 0;
        q.double_sided = true;
        quads.push_back(q);
      }
    }
  }
}

struct ClipVert {
  gpu_apriltags::Vec3 cam;
  float u_m;
  float z_m;
};

struct ScreenVert {
  float sx;
  float sy;
  float inv_z;
  float u_over_z;
  float z_over_z;
};

void RasterizeTriangleHalfRes(const ScreenVert& a, const ScreenVert& b,
                              const ScreenVert& c, int hb_w, int hb_h,
                              const FieldQuad3D& q, uint8_t* hb_gray,
                              float* hb_zbuf) noexcept {
  if (hb_w <= 0 || hb_h <= 0) return;
  if (!std::isfinite(a.sx) || !std::isfinite(a.sy) || !std::isfinite(b.sx) ||
      !std::isfinite(b.sy) || !std::isfinite(c.sx) || !std::isfinite(c.sy)) {
    return;
  }
  const float min_xf = std::min({a.sx, b.sx, c.sx});
  const float max_xf = std::max({a.sx, b.sx, c.sx});
  const float min_yf = std::min({a.sy, b.sy, c.sy});
  const float max_yf = std::max({a.sy, b.sy, c.sy});
  const float max_w_f = static_cast<float>(hb_w - 1);
  const float max_h_f = static_cast<float>(hb_h - 1);
  if (max_xf < 0.0f || min_xf > max_w_f || max_yf < 0.0f || min_yf > max_h_f) {
    return;
  }
  // Clamp in float BEFORE static_cast<int> so near-plane projections outside
  // INT_MAX never invoke float-to-int UB.
  const int x0 =
      static_cast<int>(std::clamp(std::floor(min_xf), 0.0f, max_w_f));
  const int x1 =
      static_cast<int>(std::clamp(std::ceil(max_xf), 0.0f, max_w_f));
  const int y0 =
      static_cast<int>(std::clamp(std::floor(min_yf), 0.0f, max_h_f));
  const int y1 =
      static_cast<int>(std::clamp(std::ceil(max_yf), 0.0f, max_h_f));
  if (x0 > x1 || y0 > y1) return;

  auto edge = [](float ax, float ay, float bx, float by, float px,
                 float py) noexcept {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
  };
  const float area = edge(a.sx, a.sy, b.sx, b.sy, c.sx, c.sy);
  if (std::abs(area) < 1e-4f) return;
  const float inv_area = 1.0f / area;

  const float dw0_dx = (c.sy - b.sy) * inv_area;
  const float dw1_dx = (a.sy - c.sy) * inv_area;
  const float dw2_dx = (b.sy - a.sy) * inv_area;

  for (int y = y0; y <= y1; ++y) {
    const float py = static_cast<float>(y) + 0.5f;
    const float px0 = static_cast<float>(x0) + 0.5f;
    float w0 = edge(b.sx, b.sy, c.sx, c.sy, px0, py) * inv_area;
    float w1 = edge(c.sx, c.sy, a.sx, a.sy, px0, py) * inv_area;
    float w2 = edge(a.sx, a.sy, b.sx, b.sy, px0, py) * inv_area;
    uint8_t* gray_row = hb_gray + static_cast<size_t>(y) * hb_w;
    float* z_row = hb_zbuf + static_cast<size_t>(y) * hb_w;
    for (int x = x0; x <= x1; ++x) {
      if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
        const float inv_z = w0 * a.inv_z + w1 * b.inv_z + w2 * c.inv_z;
        if (inv_z > 1e-4f) {
          const float depth = 1.0f / inv_z;
          if (depth < z_row[x]) {
            z_row[x] = depth;
            const float u_m =
                (w0 * a.u_over_z + w1 * b.u_over_z + w2 * c.u_over_z) * depth;
            const float z_m =
                (w0 * a.z_over_z + w1 * b.z_over_z + w2 * c.z_over_z) * depth;
            gray_row[x] = ShadeWallPixel(q.kind, q.base_gray, u_m, z_m,
                                         q.z_bot_m, q.z_top_m, q.u_len_m, depth);
          }
        }
      }
      w0 += dw0_dx;
      w1 += dw1_dx;
      w2 += dw2_dx;
    }
  }
}

struct BackdropDepthView {
  const float* data{nullptr};
  int width{0};
  int height{0};
};

BackdropDepthView RenderField3DBackdrop(const FieldLayout& layout,
                                        const gpu_apriltags::CameraModel& camera,
                                        const gpu_apriltags::SE3& T_field_cam,
                                        const gpu_apriltags::SE3& T_cam_field,
                                        std::vector<uint8_t>& gray_out) {
  const int W = camera.width;
  const int H = camera.height;
  const int hb_w = (W + 1) / 2;
  const int hb_h = (H + 1) / 2;
  const size_t hb_pixels = static_cast<size_t>(hb_w) * static_cast<size_t>(hb_h);

  thread_local std::vector<uint8_t> hb_gray;
  thread_local std::vector<float> hb_zbuf;
  thread_local std::vector<FieldQuad3D> quads;
  hb_gray.resize(hb_pixels);
  hb_zbuf.resize(hb_pixels);

  const double min_x = layout.min_x_m();
  const double max_x = layout.max_x_m();
  const double min_y = layout.min_y_m();
  const double max_y = layout.max_y_m();
  const double field_l = max_x - min_x;
  const double field_w = max_y - min_y;
  const double half_l = 0.5 * field_l;
  const double half_w = 0.5 * field_w;
  const double zone_line = std::min(4.0, 0.28 * field_l);

  const double fx = std::max(1.0, camera.fx);
  const double fy = std::max(1.0, camera.fy);
  const double cx = camera.cx;
  const double cy = camera.cy;
  const double inv_fx = 1.0 / fx;
  const double inv_fy = 1.0 / fy;

  const auto& R = T_field_cam.R;
  const double cam_x = T_field_cam.t[0];
  const double cam_y = T_field_cam.t[1];
  const double cam_z = std::max(0.02, T_field_cam.t[2]);

  // Incremental ray-direction step per half-res column (+2 full-res pixels).
  const double dux = R[0] * (2.0 * inv_fx);
  const double duy = R[3] * (2.0 * inv_fx);
  const double duz = R[6] * (2.0 * inv_fx);

  // Pass 1: Analytical venue backdrop + perspective FRC field carpet (z = 0).
  for (int hy = 0; hy < hb_h; ++hy) {
    const double v = static_cast<double>(2 * hy) + 0.5;
    const double ry = (v - cy) * inv_fy;
    const double rx0 = (0.5 - cx) * inv_fx;
    double dx = R[0] * rx0 + R[1] * ry + R[2];
    double dy = R[3] * rx0 + R[4] * ry + R[5];
    double dz = R[6] * rx0 + R[7] * ry + R[8];
    uint8_t* gray_row = hb_gray.data() + static_cast<size_t>(hy) * hb_w;
    float* z_row = hb_zbuf.data() + static_cast<size_t>(hy) * hb_w;

    for (int hx = 0; hx < hb_w; ++hx) {
      if (dz >= -1e-4) {
        // Above horizon: dark arena ceiling gradient + subtle overhead light bands.
        const double inv_len = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
        const double elev = std::clamp(dz * inv_len, 0.0, 1.0);
        int sky = 56 - static_cast<int>(elev * 24.0);
        if (std::abs(elev - 0.24) < 0.025 || std::abs(elev - 0.44) < 0.025) {
          sky += 8;
        }
        gray_row[hx] = static_cast<uint8_t>(std::clamp(sky, 30, 68));
        z_row[hx] = 1e6f;
      } else {
        // Intersect ray with floor plane z = 0; t is exact optical z_cam depth.
        const double t = cam_z / (-dz);
        const double wx = cam_x + t * dx;
        const double wy = cam_y + t * dy;
        z_row[hx] = static_cast<float>(t);

        if (wx >= min_x && wx <= max_x && wy >= min_y && wy <= max_y) {
          const double fx_pos = wx - min_x;
          const double fy_pos = wy - min_y;
          int cval = (fx_pos < zone_line)
                         ? 96
                         : ((fx_pos > field_l - zone_line) ? 76 : 85);
          const int ix = static_cast<int>(std::floor(fx_pos));
          const int iy = static_cast<int>(std::floor(fy_pos));
          cval += (((ix ^ iy) & 1) ? 3 : -3);

          // Soft 1 m perspective grid guides for immediate motion/speed cues.
          if (t < 11.0) {
            const double gx = fx_pos - std::floor(fx_pos);
            const double gy = fy_pos - std::floor(fy_pos);
            if (gx < 0.028 || gx > 0.972 || gy < 0.028 || gy > 0.972) {
              cval += 7;
            }
          }

          // Crisp field tape markings (perimeter, center line, zone lines,
          // center circle).
          const bool on_border =
              (fx_pos < 0.06 || fx_pos > field_l - 0.06 || fy_pos < 0.06 ||
               fy_pos > field_w - 0.06);
          const bool on_center_line = (std::abs(fx_pos - half_l) < 0.038);
          const bool on_zone_line =
              (std::abs(fx_pos - zone_line) < 0.032 ||
               std::abs(fx_pos - (field_l - zone_line)) < 0.032);
          const double cr = std::hypot(fx_pos - half_l, fy_pos - half_w);
          const bool on_center_circle = (std::abs(cr - 1.25) < 0.038);
          if (on_border || on_center_line || on_zone_line || on_center_circle) {
            cval = 158;
          }

          if (t > 10.0) {
            const double fog = std::clamp((t - 10.0) * 0.03, 0.0, 0.45);
            cval = static_cast<int>(static_cast<double>(cval) * (1.0 - fog) +
                                    66.0 * fog);
          }
          gray_row[hx] = static_cast<uint8_t>(std::clamp(cval, 36, 166));
        } else {
          // Outer venue concrete floor.
          const int cx_tile = static_cast<int>(std::floor(wx * 0.5));
          const int cy_tile = static_cast<int>(std::floor(wy * 0.5));
          int fval = 50 + (((cx_tile ^ cy_tile) & 1) ? 3 : -3);
          if (t > 12.0) {
            const double fog = std::clamp((t - 12.0) * 0.03, 0.0, 0.4);
            fval = static_cast<int>(static_cast<double>(fval) * (1.0 - fog) +
                                    56.0 * fog);
          }
          gray_row[hx] = static_cast<uint8_t>(std::clamp(fval, 36, 70));
        }
      }
      dx += dux;
      dy += duy;
      dz += duz;
    }
  }

  // Pass 2: Z-buffered 3D perimeter walls, hubs, trench arches & tag panels.
  BuildFieldSceneQuads(layout, quads);
  constexpr double kNearZ = 0.15;

  for (const auto& q : quads) {
    if (!q.double_sided) {
      const double qx = 0.25 * (q.pts[0][0] + q.pts[1][0] + q.pts[2][0] + q.pts[3][0]);
      const double qy = 0.25 * (q.pts[0][1] + q.pts[1][1] + q.pts[2][1] + q.pts[3][1]);
      const double qz = 0.25 * (q.pts[0][2] + q.pts[1][2] + q.pts[2][2] + q.pts[3][2]);
      const double facing = (cam_x - qx) * q.normal[0] +
                            (cam_y - qy) * q.normal[1] +
                            (cam_z - qz) * q.normal[2];
      if (facing <= 0.0) continue;
    }

    const std::array<ClipVert, 4> in_poly = {{
        {T_cam_field.transform_point(q.pts[0]), q.u_offset_m, q.z_bot_m},
        {T_cam_field.transform_point(q.pts[1]), q.u_offset_m + q.u_len_m,
         q.z_bot_m},
        {T_cam_field.transform_point(q.pts[2]), q.u_offset_m + q.u_len_m,
         q.z_top_m},
        {T_cam_field.transform_point(q.pts[3]), q.u_offset_m, q.z_top_m},
    }};

    bool any_in_front = false;
    for (const auto& v : in_poly) {
      if (v.cam[2] > kNearZ) {
        any_in_front = true;
        break;
      }
    }
    if (!any_in_front) continue;

    // Sutherland-Hodgman clip against near plane z >= kNearZ.
    std::array<ClipVert, 6> clipped{};
    size_t clip_n = 0;
    for (size_t i = 0; i < 4; ++i) {
      const ClipVert& cur = in_poly[i];
      const ClipVert& nxt = in_poly[(i + 1) & 3u];
      const bool cur_in = (cur.cam[2] >= kNearZ);
      const bool nxt_in = (nxt.cam[2] >= kNearZ);
      if (cur_in && clip_n < clipped.size()) {
        clipped[clip_n++] = cur;
      }
      if (cur_in != nxt_in && clip_n < clipped.size()) {
        const double denom = nxt.cam[2] - cur.cam[2];
        const double alpha =
            (std::abs(denom) > 1e-9) ? ((kNearZ - cur.cam[2]) / denom) : 0.0;
        ClipVert iv;
        iv.cam = {
            cur.cam[0] + alpha * (nxt.cam[0] - cur.cam[0]),
            cur.cam[1] + alpha * (nxt.cam[1] - cur.cam[1]),
            kNearZ,
        };
        iv.u_m = cur.u_m + static_cast<float>(alpha) * (nxt.u_m - cur.u_m);
        iv.z_m = cur.z_m + static_cast<float>(alpha) * (nxt.z_m - cur.z_m);
        clipped[clip_n++] = iv;
      }
    }
    if (clip_n < 3) continue;

    std::array<ScreenVert, 6> sverts{};
    bool proj_ok = true;
    for (size_t i = 0; i < clip_n; ++i) {
      const auto pr = camera.project(clipped[i].cam);
      if (!pr.valid || !std::isfinite(pr.u) || !std::isfinite(pr.v)) {
        proj_ok = false;
        break;
      }
      const float inv_z = static_cast<float>(1.0 / clipped[i].cam[2]);
      sverts[i] = ScreenVert{
          .sx = static_cast<float>(0.5 * pr.u),
          .sy = static_cast<float>(0.5 * pr.v),
          .inv_z = inv_z,
          .u_over_z = clipped[i].u_m * inv_z,
          .z_over_z = clipped[i].z_m * inv_z,
      };
    }
    if (!proj_ok) continue;

    for (size_t i = 1; i + 1 < clip_n; ++i) {
      RasterizeTriangleHalfRes(sverts[0], sverts[i], sverts[i + 1], hb_w, hb_h,
                               q, hb_gray.data(), hb_zbuf.data());
    }
  }

  // Upsample 2x2 half-res backdrop into full-resolution Gray8 image buffer.
  for (int hy = 0; hy < hb_h; ++hy) {
    const uint8_t* src = hb_gray.data() + static_cast<size_t>(hy) * hb_w;
    const int y0 = 2 * hy;
    const int y1 = std::min(H - 1, y0 + 1);
    uint8_t* dst0 = gray_out.data() + static_cast<size_t>(y0) * W;
    uint8_t* dst1 = gray_out.data() + static_cast<size_t>(y1) * W;
    int x = 0;
    for (int hx = 0; hx < hb_w; ++hx) {
      const uint8_t v = src[hx];
      dst0[x] = v;
      dst1[x] = v;
      if (x + 1 < W) {
        dst0[x + 1] = v;
        dst1[x + 1] = v;
      }
      x += 2;
    }
  }
  return BackdropDepthView{hb_zbuf.data(), hb_w, hb_h};
}

}  // namespace

std::vector<RenderedTagGroundTruth> RenderFieldTagsGray8(
    const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
    const CameraExtrinsics& extrinsics,
    const gpu_apriltags::SE3& T_field_robot, std::vector<uint8_t>& gray_out,
    const SyntheticRenderOptions& opts) {
  std::vector<RenderedTagGroundTruth> visible;
  if (camera.width <= 0 || camera.height <= 0) return visible;

  const int W = camera.width;
  const int H = camera.height;
  gray_out.resize(static_cast<size_t>(W) * static_cast<size_t>(H));

  const auto T_field_cam = T_field_robot.compose(extrinsics.ToRobotFromCamera());
  const auto T_cam_field = T_field_cam.inverse();

  BackdropDepthView backdrop_zbuf{};
  if (opts.render_3d_field && layout.length_m > 0.0 && layout.width_m > 0.0) {
    backdrop_zbuf =
        RenderField3DBackdrop(layout, camera, T_field_cam, T_cam_field, gray_out);
  } else {
    // Subtle background checkerboard/gradient so unit tests & non-field layouts
    // keep their exact deterministic baseline backdrop.
    for (int y = 0; y < H; ++y) {
      uint8_t* row = gray_out.data() + static_cast<size_t>(y) * W;
      const int base = static_cast<int>(opts.background_gray) -
                       kBgGradientHalfSwing +
                       (kBgGradientFullSwing * y) / std::max(1, H);
      for (int x = 0; x < W; ++x) {
        const int v = std::clamp(
            base + (((x >> kBgCheckerShiftBits) ^ (y >> kBgCheckerShiftBits)) & 1
                        ? kBgCheckerDelta
                        : -kBgCheckerDelta),
            kBgMinGray, kBgMaxGray);
        row[x] = static_cast<uint8_t>(v);
      }
    }
  }
  const auto& family_spec = gpu_apriltags::get_builtin_family(opts.family);
  const int tw = static_cast<int>(family_spec.total_width);
  const int wb = static_cast<int>(family_spec.width_at_border);
  const double outer_scale = static_cast<double>(tw) / static_cast<double>(wb);

  // Depth-sort visible tags far-to-near so nearer tags occlude farther ones.
  struct Candidate {
    const FieldTag* tag;
    gpu_apriltags::SE3 T_cam_at;
    double range_m;
    std::array<std::array<double, 2>, 4> corners_px;
  };
  std::vector<Candidate> candidates;

  for (const auto& tag : layout.tags) {
    if (opts.visible_tag_mask.has_value()) {
      if (tag.id < 1 || tag.id > kMaxVisibilityMaskTagId ||
          ((*opts.visible_tag_mask >> static_cast<unsigned>(tag.id - 1)) &
           1ULL) == 0ULL) {
        continue;
      }
    }
    const auto T_cam_at = T_cam_field.compose(tag.T_field_tag_at);
    const double z = T_cam_at.t[2];
    const double range = gpu_apriltags::vec3_norm(T_cam_at.t);
    if (z <= opts.min_range_m || range < opts.min_range_m || range > opts.max_range_m) {
      continue;
    }
    // Tag +Z points INTO the tag (away from camera). Camera views the front when
    // the tag's +Z axis aligns with the camera ray to the tag center.
    const gpu_apriltags::Vec3 tag_z_in_cam = {T_cam_at.R[2], T_cam_at.R[5], T_cam_at.R[8]};
    const gpu_apriltags::Vec3 ray_dir = gpu_apriltags::vec3_scale(T_cam_at.t, 1.0 / range);
    const double facing = gpu_apriltags::vec3_dot(tag_z_in_cam, ray_dir);
    if (facing < opts.min_facing_cos) continue;

    const auto obj_corners = gpu_apriltags::tag_object_corners(tag.tag_size_m);
    std::array<std::array<double, 2>, 4> img_corners{};
    bool all_in = true;
    for (int i = 0; i < 4; ++i) {
      const auto p_cam = T_cam_at.transform_point(obj_corners[i]);
      if (p_cam[2] <= kRenderMinCornerDepthM) {
        all_in = false;
        break;
      }
      const auto proj = camera.project(p_cam);
      if (!proj.valid || proj.u < kRenderImageMarginPx ||
          proj.u >= static_cast<double>(W) - kRenderImageMarginPx ||
          proj.v < kRenderImageMarginPx ||
          proj.v >= static_cast<double>(H) - kRenderImageMarginPx) {
        all_in = false;
        break;
      }
      img_corners[i] = {proj.u, proj.v};
    }
    if (!all_in) continue;

    double min_edge = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
      const int j = (i + 1) % 4;
      const double dx = img_corners[j][0] - img_corners[i][0];
      const double dy = img_corners[j][1] - img_corners[i][1];
      min_edge = std::min(min_edge, std::hypot(dx, dy));
    }
    if (min_edge < opts.min_tag_edge_px) continue;

    candidates.push_back(Candidate{&tag, T_cam_at, range, img_corners});
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) {
              return a.range_m > b.range_m;
            });

  // Render each tag by back-projecting pixels in its screen-space bounding box
  // onto the tag plane (exact under Brown-Conrady & Kannala-Brandt distortion!).
  for (const auto& c : candidates) {
    const double half_border = 0.5 * c.tag->tag_size_m;
    const double half_outer =
        half_border * outer_scale * kRenderQuietZoneScale;  // quiet zone
    const std::array<gpu_apriltags::Vec3, 4> outer_pts = {{
        {-half_outer,  half_outer, 0.0},
        { half_outer,  half_outer, 0.0},
        { half_outer, -half_outer, 0.0},
        {-half_outer, -half_outer, 0.0},
    }};
    double umin = static_cast<double>(W), umax = 0.0;
    double vmin = static_cast<double>(H), vmax = 0.0;
    for (const auto& op : outer_pts) {
      const auto pc = c.T_cam_at.transform_point(op);
      if (pc[2] > kRenderMinOuterDepthM) {
        const auto pr = camera.project(pc);
        if (pr.valid) {
          umin = std::min(umin, pr.u);
          umax = std::max(umax, pr.u);
          vmin = std::min(vmin, pr.v);
          vmax = std::max(vmax, pr.v);
        }
      }
    }
    const int x0 =
        std::max(0, static_cast<int>(std::floor(umin)) - kRenderBboxPadPx);
    const int x1 =
        std::min(W - 1, static_cast<int>(std::ceil(umax)) + kRenderBboxPadPx);
    const int y0 =
        std::max(0, static_cast<int>(std::floor(vmin)) - kRenderBboxPadPx);
    const int y1 =
        std::min(H - 1, static_cast<int>(std::ceil(vmax)) + kRenderBboxPadPx);

    const auto T_at_cam = c.T_cam_at.inverse();
    const auto grid = BuildTagGrid(family_spec, c.tag->id);
    const double cell_m = c.tag->tag_size_m / static_cast<double>(wb);
    const double half_total_m = 0.5 * static_cast<double>(tw) * cell_m;

    // 2x2 supersampling for crisp anti-aliased subpixel edges, depth-tested
    // against the 3D field backdrop Z-buffer so Hubs/Trenches occlude tags
    // behind them instead of letting cameras X-ray through structures.
    const bool has_backdrop_zbuf =
        (backdrop_zbuf.data != nullptr && backdrop_zbuf.width > 0 &&
         backdrop_zbuf.height > 0);
    // 5 cm depth bias absorbs half-res Z-buffer quantization at oblique angles
    // on a tag's own backset wall/Hub/Trench face (1.2-1.8 cm behind the tag)
    // while cleanly blocking X-ray through solid Hubs/Trenches (>= 25 cm).
    constexpr double kTagDepthBiasM = 0.05;
    int tag_visible_subsamples = 0;
    constexpr std::array<double, 2> kSub = {-0.25, 0.25};
    for (int py = y0; py <= y1; ++py) {
      uint8_t* row = gray_out.data() + static_cast<size_t>(py) * W;
      const float* z_row =
          has_backdrop_zbuf
              ? (backdrop_zbuf.data +
                 static_cast<size_t>(std::min(py >> 1, backdrop_zbuf.height - 1)) *
                     static_cast<size_t>(backdrop_zbuf.width))
              : nullptr;
      for (int px = x0; px <= x1; ++px) {
        const double max_unoccluded_z =
            z_row ? (static_cast<double>(
                         z_row[std::min(px >> 1, backdrop_zbuf.width - 1)]) +
                     kTagDepthBiasM)
                  : std::numeric_limits<double>::infinity();
        double accum = 0.0;
        int hits = 0;
        for (double dy : kSub) {
          for (double dx : kSub) {
            const auto ray = camera.unproject(px + 0.5 + dx, py + 0.5 + dy);
            // Ray in tag frame: O + s * D, intersect with z_tag = 0.
            const gpu_apriltags::Vec3 D_tag =
                gpu_apriltags::mat3_vec(T_at_cam.R, ray);
            if (std::abs(D_tag[2]) < kRenderRayPlaneEps) continue;
            const double s = -T_at_cam.t[2] / D_tag[2];
            if (s <= 0.0) continue;
            const double tag_z_cam = s * ray[2];
            if (tag_z_cam > max_unoccluded_z) continue;
            const double tx = T_at_cam.t[0] + s * D_tag[0];
            const double ty = T_at_cam.t[1] + s * D_tag[1];
            if (std::abs(tx) <= half_outer && std::abs(ty) <= half_outer) {
              ++hits;
              ++tag_visible_subsamples;
              if (std::abs(tx) < half_total_m && std::abs(ty) < half_total_m) {
                const int gx = std::clamp(
                    static_cast<int>(std::floor((tx + half_total_m) / cell_m)),
                    0, tw - 1);
                const int gy = std::clamp(
                    static_cast<int>(std::floor((ty + half_total_m) / cell_m)),
                    0, tw - 1);
                const uint8_t bit = grid[static_cast<size_t>(gy * tw + gx)];
                accum += bit ? static_cast<double>(opts.white_level)
                             : static_cast<double>(opts.black_level);
              } else {
                // White quiet-zone border around tag
                accum += static_cast<double>(opts.white_level);
              }
            }
          }
        }
        if (hits > 0) {
          const double bg = static_cast<double>(row[px]);
          const double val = (accum + static_cast<double>(4 - hits) * bg) *
                             kRenderSupersampleWeight;
          row[px] = static_cast<uint8_t>(
              std::clamp(std::lround(val), kGray8Min, kGray8Max));
        }
      }
    }

    if (!has_backdrop_zbuf || tag_visible_subsamples > 0) {
      visible.push_back(RenderedTagGroundTruth{
          c.tag->id, c.corners_px, c.range_m});
    }
  }

  if (opts.noise_sigma > 0.0) {
    std::mt19937_64 rng(opts.rng_seed);
    std::normal_distribution<double> dist(0.0, opts.noise_sigma);
    for (uint8_t& px : gray_out) {
      px = static_cast<uint8_t>(std::clamp(
          std::lround(static_cast<double>(px) + dist(rng)), kGray8Min,
          kGray8Max));
    }
  }
  return visible;
}

}  // namespace vision
