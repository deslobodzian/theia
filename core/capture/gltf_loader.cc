#include "core/capture/gltf_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numbers>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "gpu_apriltags/pose.hpp"

namespace vision {
namespace {

// glTF 2.0 accessor component types and primitive topology modes.
constexpr int kGltfComponentByte = 5120;
constexpr int kGltfComponentUnsignedByte = 5121;
constexpr int kGltfComponentShort = 5122;
constexpr int kGltfComponentUnsignedShort = 5123;
constexpr int kGltfComponentUnsignedInt = 5125;
constexpr int kGltfComponentFloat = 5126;
constexpr int kGltfPrimitiveModeTriangles = 4;

// Safety caps to prevent OOM or stack overflow on malformed/adversarial .glb files.
constexpr size_t kMaxGlbVertices = 4'000'000u;
constexpr size_t kMaxGlbIndices = 12'000'000u;
constexpr size_t kMaxGlbInstances = 200'000u;
// Small meshes below these limits are baked flat in world space (1 identity
// instance); larger instanced CAD assemblies stay hardware-instanced on GPU.
constexpr size_t kBakeFlattenMaxVertices = 250'000u;
constexpr size_t kBakeFlattenMaxIndices = 750'000u;
// When a massive CAD assembly exceeds this triangle count, skip microscopic
// fasteners (< 3.5 cm diagonal) that are sub-pixel noise in a full FRC arena.
constexpr uint64_t kMassiveCadLodThresholdTris = 2'000'000u;
constexpr double kMassiveCadMinPartDiagM = 0.035;
// Watertight Rossignac-Borrel spatial vertex-clustering LOD parameters.
// Meshes with few unique or instanced triangles are left completely untouched.
constexpr size_t kLodMinUniqueTris = 256u;
constexpr uint64_t kLodMinInstancedTris = 6'000u;
constexpr size_t kLodMinTargetTrisPerMesh = 64u;
constexpr size_t kLodMinSurvivingTris = 4u;
constexpr double kLodMinImportanceDiagM = 0.04;
// Surface area scales with diag^2: allocates near-full fidelity to large
// foreground structures (ramps, Hubs, walls, polycarbonate) while collapsing
// over-tessellated small CAD parts and high-instance game pieces cleanly.
constexpr double kLodImportanceDiagExponent = 2.0;
constexpr int kLodBudgetWaterfillPasses = 5;
// Area-to-cell calibration: on a 2D manifold surface, a grid cell of side c
// covers ~c^2 area and emits ~1.8 triangles on average.
constexpr double kClusterCellAreaFactor = 1.8;
constexpr double kClusterMinDiagM = 1e-6;
constexpr double kClusterMinAreaDiagFrac = 0.05;
constexpr double kClusterMinCellSizeM = 0.0005;
constexpr double kClusterMaxCellSizeM = 0.028;
constexpr double kClusterMaxCellDiagFrac = 0.18;
constexpr double kClusterMinVertexWeightFrac = 1e-6;
constexpr double kClusterAreaEps = 1e-12;
constexpr double kClusterOutputTriAreaEps = 1e-10;
// Sharp-crease detection thresholds: smooth curved surfaces (e.g. Fuel spheres)
// keep smooth vertex normals, while sharp CAD bends/flanges split normals at
// the exact same watertight 3D vertex position to eliminate pillow shading.
constexpr double kCreaseCellMinNormalDot = 0.78;
constexpr double kCreaseFaceNormalAlignCos = 0.90;
constexpr double kCreaseNormalQuantScale = 16.0;
constexpr double kQemRegFactor = 1e-4;
constexpr double kQemMinTrace = 1e-12;
constexpr double kCholeskyMinDiag = 1e-18;
constexpr double kQemClampTolCellFrac = 0.05;
constexpr double kClusterRefineOvershootRatio = 1.85;
constexpr double kClusterRefineUndershootRatio = 0.35;
constexpr size_t kClusterRefineUndershootMaxTris = 128u;
constexpr size_t kClusterRefineUndershootMinInputTris = 256u;
constexpr double kClusterRefineScaleMin = 0.35;
constexpr double kClusterRefineScaleMax = 2.8;
constexpr double kClusterRefineMinChangeFrac = 0.05;
constexpr double kClusterFallbackCellScale = 0.45;
constexpr int kClusterMaxAdaptivePasses = 3;
constexpr uint64_t kClusterCoordMax = (uint64_t{1} << 20u) - 1u;
constexpr unsigned kClusterKeyShiftX = 42u;
constexpr unsigned kClusterKeyShiftY = 21u;
constexpr uint64_t kSplitMixMul = 0x9E3779B97F4A7C15ULL;
// Padding added to per-instance bounding sphere radius (meters) for float32 safety.
constexpr double kBoundSphereFloatPadM = 0.001;
constexpr float kMinVisibleAlpha = 0.01f;
constexpr int kMaxGlbNodeDepth = 64;
constexpr double kNormalEps = 1e-12;
constexpr double kDetEps = 1e-12;
constexpr double kFieldAspectAlignRatio = 1.15;
constexpr double kMinFieldFootprintExtentM = 1.0;

// Auto Z-up detection for horizontal CAD field exports (e.g. Onshape PTC) that
// emit native Z-up meters without setting glTF asset.extras.z_up.
constexpr double kAutoZUpMinHorizontalExtentM = 4.0;
constexpr double kAutoZUpMinVerticalExtentM = 0.10;
constexpr double kAutoZUpMaxVerticalExtentM = 12.0;
constexpr double kAutoZUpHeightRatio = 0.65;
constexpr double kAutoZUpFloorTolM = 0.50;

// Origin-centered CAD detection: preserves exact CAD (0, 0, 0) field center
// even when asymmetric sideline props (e.g. scoring tables) skew raw AABB Y.
constexpr double kOriginCenteredFieldFraction = 0.25;
constexpr double kOriginCenteredFloorTolM = 0.20;

// Byte / normalization constants.
constexpr unsigned kBitsPerByte = 8u;
constexpr float kU8NormScale = 1.0f / 255.0f;
constexpr float kU16NormScale = 1.0f / 65535.0f;
constexpr int kBase64Invalid = -1;
constexpr size_t kBase64TableSize = 256u;
constexpr uint32_t kBase64Mask = 0xFFu;

// Procedural 3D FRC field architecture dimensions (meters).
constexpr double kWallBacksetM = 0.015;
constexpr double kAllianceWallKickplateZM = 0.12;
constexpr double kAllianceWallSolidTopZM = 1.05;
constexpr double kAllianceWallGlassTopZM = 1.88;
constexpr double kAllianceWallHeaderTopZM = 1.96;
constexpr double kAllianceWallThickM = 0.06;
constexpr double kAllianceWallBaySpacingM = 1.85;
constexpr double kAllianceWallPostWidthM = 0.075;

constexpr double kGuardrailKickplateZM = 0.10;
constexpr double kGuardrailLowerTopZM = 0.48;
constexpr double kGuardrailGlassTopZM = 0.98;
constexpr double kGuardrailHeaderTopZM = 1.05;
constexpr double kGuardrailThickM = 0.045;
constexpr double kGuardrailPostSpacingM = 2.00;
constexpr double kGuardrailPostWidthM = 0.065;

constexpr double kVenueFloorMarginM = 6.5;
constexpr double kVenueWallHeightM = 7.2;
constexpr double kVenueWallThickM = 0.15;
constexpr double kVenueBannerBotZM = 3.2;
constexpr double kVenueBannerTopZM = 4.5;
constexpr double kVenueCeilingLightZM = 6.2;
constexpr double kVenueLightHalfLenM = 1.35;
constexpr double kVenueLightHalfWidM = 0.28;
constexpr double kVenueLightThickM = 0.08;
constexpr int kVenueLightCountX = 3;
constexpr int kVenueLightCountY = 2;

constexpr double kInteriorClusterDistM = 1.45;
constexpr double kPerimeterTagMarginM = 0.25;
constexpr double kHubMinSpanM = 0.40;
constexpr double kHubInsetM = 0.018;
constexpr double kHubExtraTopM = 0.72;
constexpr double kHubSkirtHeightM = 0.24;
constexpr double kHubRimHeightM = 0.14;
constexpr double kHubCornerPostHalfM = 0.045;
constexpr double kHubChuteInsetM = 0.18;
constexpr double kHubChuteDepthM = 0.12;

constexpr double kTrenchMaxSpanM = 0.30;
constexpr double kTrenchBeamHalfWidthM = 0.62;
constexpr double kTrenchBeamExtraTopM = 0.30;
constexpr double kTrenchBeamMinBotZM = 0.52;
constexpr double kTrenchMinHalfThickM = 0.022;
constexpr double kTrenchInsetM = 0.012;
constexpr double kTrenchPillarExtraThickM = 0.03;
constexpr double kTrenchPillarWidthM = 0.13;

constexpr double kStandalonePanelBacksetM = 0.018;
constexpr double kStandalonePanelHalfWidthM = 0.28;
constexpr double kStandalonePanelThickM = 0.045;
constexpr double kStandalonePanelExtraTopM = 0.34;
constexpr double kStandaloneBaseHalfDepthM = 0.18;
constexpr double kStandaloneBaseHeightM = 0.06;

constexpr double kGamePieceRadiusM = 0.115;
constexpr double kGamePieceClearanceM = 0.65;
constexpr int kGamePieceLatSegs = 6;
constexpr int kGamePieceLonSegs = 12;

using Mat4 = std::array<double, 16>;
using Vec3d = std::array<double, 3>;

uint32_t ReadLeU32(std::span<const uint8_t> data, size_t offset) noexcept {
  return static_cast<uint32_t>(data[offset]) |
         (static_cast<uint32_t>(data[offset + 1u]) << kBitsPerByte) |
         (static_cast<uint32_t>(data[offset + 2u]) << (2u * kBitsPerByte)) |
         (static_cast<uint32_t>(data[offset + 3u]) << (3u * kBitsPerByte));
}

uint16_t ReadLeU16(const uint8_t* ptr) noexcept {
  return static_cast<uint16_t>(ptr[0]) |
         static_cast<uint16_t>(static_cast<uint16_t>(ptr[1]) << kBitsPerByte);
}

float ReadLeF32(const uint8_t* ptr) noexcept {
  uint32_t bits = static_cast<uint32_t>(ptr[0]) |
                  (static_cast<uint32_t>(ptr[1]) << kBitsPerByte) |
                  (static_cast<uint32_t>(ptr[2]) << (2u * kBitsPerByte)) |
                  (static_cast<uint32_t>(ptr[3]) << (3u * kBitsPerByte));
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

Mat4 Mat4Identity() noexcept {
  return {
      1.0, 0.0, 0.0, 0.0,  //
      0.0, 1.0, 0.0, 0.0,  //
      0.0, 0.0, 1.0, 0.0,  //
      0.0, 0.0, 0.0, 1.0,
  };
}

Mat4 Mat4Mul(const Mat4& a, const Mat4& b) noexcept {
  Mat4 c{};
  for (size_t col = 0; col < 4u; ++col) {
    for (size_t row = 0; row < 4u; ++row) {
      double sum = 0.0;
      for (size_t k = 0; k < 4u; ++k) {
        sum += a[k * 4u + row] * b[col * 4u + k];
      }
      c[col * 4u + row] = sum;
    }
  }
  return c;
}

Vec3d Mat4TransformPoint(const Mat4& m, const Vec3d& p) noexcept {
  return {
      m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
      m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
      m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  };
}

Vec3d Vec3Cross(const Vec3d& a, const Vec3d& b) noexcept {
  return {
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
  };
}

double Vec3Dot(const Vec3d& a, const Vec3d& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3d Vec3Normalize(const Vec3d& v) noexcept {
  const double len2 = Vec3Dot(v, v);
  if (!(len2 > kNormalEps) || !std::isfinite(len2)) {
    return {0.0, 0.0, 1.0};
  }
  const double inv = 1.0 / std::sqrt(len2);
  return {v[0] * inv, v[1] * inv, v[2] * inv};
}

double Mat4Upper3x3Det(const Mat4& m) noexcept {
  const Vec3d c0{m[0], m[1], m[2]};
  const Vec3d c1{m[4], m[5], m[6]};
  const Vec3d c2{m[8], m[9], m[10]};
  return Vec3Dot(c0, Vec3Cross(c1, c2));
}

Vec3d Mat4TransformNormal(const Mat4& m, const Vec3d& n) noexcept {
  const Vec3d c0{m[0], m[1], m[2]};
  const Vec3d c1{m[4], m[5], m[6]};
  const Vec3d c2{m[8], m[9], m[10]};
  const Vec3d cof0 = Vec3Cross(c1, c2);
  const Vec3d cof1 = Vec3Cross(c2, c0);
  const Vec3d cof2 = Vec3Cross(c0, c1);
  const double det = Vec3Dot(c0, cof0);
  const double sign = (det < 0.0) ? -1.0 : 1.0;
  const Vec3d res{
      sign * (cof0[0] * n[0] + cof1[0] * n[1] + cof2[0] * n[2]),
      sign * (cof0[1] * n[0] + cof1[1] * n[1] + cof2[1] * n[2]),
      sign * (cof0[2] * n[0] + cof1[2] * n[1] + cof2[2] * n[2]),
  };
  return Vec3Normalize(res);
}

Mat4 Mat4FromTrs(const Vec3d& t, const std::array<double, 4>& q_xyzw,
                 const Vec3d& s) noexcept {
  double qx = q_xyzw[0];
  double qy = q_xyzw[1];
  double qz = q_xyzw[2];
  double qw = q_xyzw[3];
  const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (qn > kNormalEps) {
    qx /= qn;
    qy /= qn;
    qz /= qn;
    qw /= qn;
  } else {
    qx = qy = qz = 0.0;
    qw = 1.0;
  }

  const double xx = qx * qx;
  const double yy = qy * qy;
  const double zz = qz * qz;
  const double xy = qx * qy;
  const double xz = qx * qz;
  const double yz = qy * qz;
  const double wx = qw * qx;
  const double wy = qw * qy;
  const double wz = qw * qz;

  const double r00 = 1.0 - 2.0 * (yy + zz);
  const double r01 = 2.0 * (xy - wz);
  const double r02 = 2.0 * (xz + wy);
  const double r10 = 2.0 * (xy + wz);
  const double r11 = 1.0 - 2.0 * (xx + zz);
  const double r12 = 2.0 * (yz - wx);
  const double r20 = 2.0 * (xz - wy);
  const double r21 = 2.0 * (yz + wx);
  const double r22 = 1.0 - 2.0 * (xx + yy);

  // Column-major T * R * S.
  return {
      r00 * s[0], r10 * s[0], r20 * s[0], 0.0,  //
      r01 * s[1], r11 * s[1], r21 * s[1], 0.0,  //
      r02 * s[2], r12 * s[2], r22 * s[2], 0.0,  //
      t[0],       t[1],       t[2],       1.0,
  };
}

bool DecodeBase64DataUri(std::string_view uri, std::string* mime_out,
                         std::vector<uint8_t>* bytes_out) {
  constexpr std::string_view kPrefix = "data:";
  if (!uri.starts_with(kPrefix)) return false;
  const size_t comma = uri.find(',');
  if (comma == std::string_view::npos) return false;
  const std::string_view header = uri.substr(kPrefix.size(), comma - kPrefix.size());
  constexpr std::string_view kBase64Suffix = ";base64";
  if (!header.ends_with(kBase64Suffix)) return false;
  if (mime_out) {
    *mime_out = std::string(header.substr(0, header.size() - kBase64Suffix.size()));
  }

  static const std::array<int, kBase64TableSize> kLut = []() {
    std::array<int, kBase64TableSize> t{};
    t.fill(kBase64Invalid);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('A' + i)] = i;
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('a' + i)] = 26 + i;
    for (int i = 0; i < 10; ++i) t[static_cast<size_t>('0' + i)] = 52 + i;
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('/')] = 63;
    return t;
  }();

  const std::string_view payload = uri.substr(comma + 1u);
  bytes_out->clear();
  bytes_out->reserve((payload.size() * 3u) / 4u);
  uint32_t acc = 0;
  int bits = 0;
  for (char ch : payload) {
    if (ch == '=') break;
    if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
    const int val = kLut[static_cast<uint8_t>(ch)];
    if (val == kBase64Invalid) return false;
    acc = (acc << 6u) | static_cast<uint32_t>(val);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes_out->push_back(static_cast<uint8_t>((acc >> bits) & kBase64Mask));
    }
  }
  return true;
}

size_t ComponentByteSize(int component_type) noexcept {
  switch (component_type) {
    case kGltfComponentByte:
    case kGltfComponentUnsignedByte:
      return 1u;
    case kGltfComponentShort:
    case kGltfComponentUnsignedShort:
      return 2u;
    case kGltfComponentUnsignedInt:
    case kGltfComponentFloat:
      return 4u;
    default:
      return 0u;
  }
}

size_t AccessorTypeComponents(std::string_view type_str) noexcept {
  if (type_str == "SCALAR") return 1u;
  if (type_str == "VEC2") return 2u;
  if (type_str == "VEC3") return 3u;
  if (type_str == "VEC4") return 4u;
  if (type_str == "MAT4") return 16u;
  return 0u;
}

struct ResolvedAccessor {
  const uint8_t* data{nullptr};
  size_t count{0};
  size_t stride{0};
  int component_type{0};
  size_t num_components{0};
  bool normalized{false};
};

bool ResolveAccessor(const nlohmann::json& doc,
                     const std::vector<std::span<const uint8_t>>& buffers,
                     int accessor_idx, ResolvedAccessor* out,
                     std::string* error) {
  if (!doc.contains("accessors") || !doc["accessors"].is_array() ||
      accessor_idx < 0 ||
      static_cast<size_t>(accessor_idx) >= doc["accessors"].size()) {
    if (error) *error = "glb: accessor index out of range";
    return false;
  }
  const auto& acc = doc["accessors"][static_cast<size_t>(accessor_idx)];
  if (!acc.is_object() || !acc.contains("bufferView") ||
      !acc["bufferView"].is_number_integer() || !acc.contains("componentType") ||
      !acc["componentType"].is_number_integer() || !acc.contains("count") ||
      !acc["count"].is_number_integer() || !acc.contains("type") ||
      !acc["type"].is_string()) {
    if (error) *error = "glb: malformed accessor entry";
    return false;
  }
  const int bv_idx = acc["bufferView"].get<int>();
  const int comp_type = acc["componentType"].get<int>();
  const int64_t count_i64 = acc["count"].get<int64_t>();
  const size_t comp_bytes = ComponentByteSize(comp_type);
  const size_t num_comps = AccessorTypeComponents(acc["type"].get<std::string>());
  if (count_i64 <= 0 || comp_bytes == 0u || num_comps == 0u) {
    if (error) *error = "glb: unsupported accessor type or count";
    return false;
  }
  const size_t count = static_cast<size_t>(count_i64);

  if (!doc.contains("bufferViews") || !doc["bufferViews"].is_array() ||
      bv_idx < 0 || static_cast<size_t>(bv_idx) >= doc["bufferViews"].size()) {
    if (error) *error = "glb: bufferView index out of range";
    return false;
  }
  const auto& bv = doc["bufferViews"][static_cast<size_t>(bv_idx)];
  if (!bv.is_object() || !bv.contains("buffer") ||
      !bv["buffer"].is_number_integer() || !bv.contains("byteLength") ||
      !bv["byteLength"].is_number_integer()) {
    if (error) *error = "glb: malformed bufferView entry";
    return false;
  }
  const int buf_idx = bv["buffer"].get<int>();
  if (buf_idx < 0 || static_cast<size_t>(buf_idx) >= buffers.size()) {
    if (error) *error = "glb: bufferView buffer index out of range";
    return false;
  }
  const int64_t bv_offset_i64 = bv.value("byteOffset", int64_t{0});
  const int64_t bv_length_i64 = bv["byteLength"].get<int64_t>();
  const int64_t acc_offset_i64 = acc.value("byteOffset", int64_t{0});
  if (bv_offset_i64 < 0 || bv_length_i64 < 0 || acc_offset_i64 < 0) {
    if (error) *error = "glb: negative bufferView/accessor byte offset";
    return false;
  }

  const size_t elem_size = comp_bytes * num_comps;
  size_t stride = elem_size;
  if (bv.contains("byteStride")) {
    if (!bv["byteStride"].is_number_integer()) {
      if (error) *error = "glb: bufferView.byteStride must be an integer";
      return false;
    }
    const int64_t bs = bv["byteStride"].get<int64_t>();
    if (bs < static_cast<int64_t>(elem_size)) {
      if (error) *error = "glb: bufferView.byteStride smaller than element size";
      return false;
    }
    stride = static_cast<size_t>(bs);
  }

  const auto buf = buffers[static_cast<size_t>(buf_idx)];
  const uint64_t bv_off = static_cast<uint64_t>(bv_offset_i64);
  const uint64_t bv_len = static_cast<uint64_t>(bv_length_i64);
  const uint64_t acc_off = static_cast<uint64_t>(acc_offset_i64);
  if (bv_off > buf.size() || bv_len > buf.size() - bv_off) {
    if (error) *error = "glb: bufferView exceeds buffer bounds";
    return false;
  }
  if (acc_off > bv_len) {
    if (error) *error = "glb: accessor byteOffset exceeds bufferView bounds";
    return false;
  }
  const uint64_t required =
      (count > 1u) ? (static_cast<uint64_t>(count - 1u) * stride + elem_size)
                   : elem_size;
  if (required > bv_len - acc_off) {
    if (error) *error = "glb: accessor element range exceeds bufferView bounds";
    return false;
  }

  out->data = buf.data() + bv_off + acc_off;
  out->count = count;
  out->stride = stride;
  out->component_type = comp_type;
  out->num_components = num_comps;
  out->normalized = acc.value("normalized", false);
  return true;
}

float ReadComponentAsFloat(const uint8_t* ptr, int component_type,
                           bool normalized) noexcept {
  switch (component_type) {
    case kGltfComponentFloat:
      return ReadLeF32(ptr);
    case kGltfComponentUnsignedByte:
      return normalized ? (static_cast<float>(ptr[0]) * kU8NormScale)
                        : static_cast<float>(ptr[0]);
    case kGltfComponentUnsignedShort: {
      const uint16_t v = ReadLeU16(ptr);
      return normalized ? (static_cast<float>(v) * kU16NormScale)
                        : static_cast<float>(v);
    }
    default:
      return 0.0f;
  }
}

bool ReadIndexValue(const ResolvedAccessor& acc, size_t i,
                    uint32_t* out) noexcept {
  const uint8_t* p = acc.data + i * acc.stride;
  switch (acc.component_type) {
    case kGltfComponentUnsignedByte:
      *out = static_cast<uint32_t>(p[0]);
      return true;
    case kGltfComponentUnsignedShort:
      *out = static_cast<uint32_t>(ReadLeU16(p));
      return true;
    case kGltfComponentUnsignedInt:
      *out = static_cast<uint32_t>(p[0]) |
             (static_cast<uint32_t>(p[1]) << kBitsPerByte) |
             (static_cast<uint32_t>(p[2]) << (2u * kBitsPerByte)) |
             (static_cast<uint32_t>(p[3]) << (3u * kBitsPerByte));
      return true;
    default:
      return false;
  }
}

bool ReadNodeLocalTransform(const nlohmann::json& node, Mat4* out,
                            std::string* error) {
  if (node.contains("matrix")) {
    const auto& m = node["matrix"];
    if (!m.is_array() || m.size() != 16u) {
      if (error) *error = "glb: node.matrix must have 16 elements";
      return false;
    }
    Mat4 mat{};
    for (size_t i = 0; i < 16u; ++i) {
      if (!m[i].is_number()) {
        if (error) *error = "glb: node.matrix element must be numeric";
        return false;
      }
      mat[i] = m[i].get<double>();
      if (!std::isfinite(mat[i])) {
        if (error) *error = "glb: node.matrix contains non-finite value";
        return false;
      }
    }
    *out = mat;
    return true;
  }

  Vec3d t{0.0, 0.0, 0.0};
  std::array<double, 4> r{0.0, 0.0, 0.0, 1.0};
  Vec3d s{1.0, 1.0, 1.0};

  if (node.contains("translation")) {
    const auto& arr = node["translation"];
    if (!arr.is_array() || arr.size() != 3u) {
      if (error) *error = "glb: node.translation must have 3 elements";
      return false;
    }
    for (size_t i = 0; i < 3u; ++i) {
      if (!arr[i].is_number()) {
        if (error) *error = "glb: node.translation element must be numeric";
        return false;
      }
      t[i] = arr[i].get<double>();
      if (!std::isfinite(t[i])) {
        if (error) *error = "glb: node.translation contains non-finite value";
        return false;
      }
    }
  }
  if (node.contains("rotation")) {
    const auto& arr = node["rotation"];
    if (!arr.is_array() || arr.size() != 4u) {
      if (error) *error = "glb: node.rotation must have 4 elements";
      return false;
    }
    for (size_t i = 0; i < 4u; ++i) {
      if (!arr[i].is_number()) {
        if (error) *error = "glb: node.rotation element must be numeric";
        return false;
      }
      r[i] = arr[i].get<double>();
      if (!std::isfinite(r[i])) {
        if (error) *error = "glb: node.rotation contains non-finite value";
        return false;
      }
    }
  }
  if (node.contains("scale")) {
    const auto& arr = node["scale"];
    if (!arr.is_array() || arr.size() != 3u) {
      if (error) *error = "glb: node.scale must have 3 elements";
      return false;
    }
    for (size_t i = 0; i < 3u; ++i) {
      if (!arr[i].is_number()) {
        if (error) *error = "glb: node.scale element must be numeric";
        return false;
      }
      s[i] = arr[i].get<double>();
      if (!std::isfinite(s[i])) {
        if (error) *error = "glb: node.scale contains non-finite value";
        return false;
      }
    }
  }
  *out = Mat4FromTrs(t, r, s);
  return true;
}

Mat4 Mat4YUpToNwuZUp() noexcept {
  // Proper right-handed rotation (det = +1): (gx, gy, gz) -> (gz, gx, gy).
  return {
      0.0, 1.0, 0.0, 0.0,  //
      0.0, 0.0, 1.0, 0.0,  //
      1.0, 0.0, 0.0, 0.0,  //
      0.0, 0.0, 0.0, 1.0,
  };
}

Mat4 Mat4RotateMinus90Z() noexcept {
  // Proper right-handed rotation (det = +1): (x, y, z) -> (y, -x, z).
  return {
      0.0, -1.0, 0.0, 0.0,  //
      1.0,  0.0, 0.0, 0.0,  //
      0.0,  0.0, 1.0, 0.0,  //
      0.0,  0.0, 0.0, 1.0,
  };
}

Mat4 Mat4Translate(double dx, double dy, double dz) noexcept {
  return {
      1.0, 0.0, 0.0, 0.0,  //
      0.0, 1.0, 0.0, 0.0,  //
      0.0, 0.0, 1.0, 0.0,  //
      dx,  dy,  dz,  1.0,
  };
}

void ComputeInstanceBoundingSphere(const Mat4& model_m, const Vec3d& local_min,
                                   const Vec3d& local_max,
                                   FieldInstance3D* inst) noexcept {
  const Vec3d local_center{0.5 * (local_min[0] + local_max[0]),
                           0.5 * (local_min[1] + local_max[1]),
                           0.5 * (local_min[2] + local_max[2])};
  const Vec3d world_center = Mat4TransformPoint(model_m, local_center);
  if (!std::isfinite(world_center[0]) || !std::isfinite(world_center[1]) ||
      !std::isfinite(world_center[2])) {
    inst->bound_cx = 0.0f;
    inst->bound_cy = 0.0f;
    inst->bound_cz = 0.0f;
    inst->bound_radius_m = 0.0f;
    return;
  }
  double max_r_sq = 0.0;
  for (int ix = 0; ix < 2; ++ix) {
    for (int iy = 0; iy < 2; ++iy) {
      for (int iz = 0; iz < 2; ++iz) {
        const Vec3d corner{ix ? local_max[0] : local_min[0],
                           iy ? local_max[1] : local_min[1],
                           iz ? local_max[2] : local_min[2]};
        const Vec3d wc = Mat4TransformPoint(model_m, corner);
        const double dx = wc[0] - world_center[0];
        const double dy = wc[1] - world_center[1];
        const double dz = wc[2] - world_center[2];
        const double r_sq = dx * dx + dy * dy + dz * dz;
        if (std::isfinite(r_sq)) {
          max_r_sq = std::max(max_r_sq, r_sq);
        }
      }
    }
  }
  inst->bound_cx = static_cast<float>(world_center[0]);
  inst->bound_cy = static_cast<float>(world_center[1]);
  inst->bound_cz = static_cast<float>(world_center[2]);
  inst->bound_radius_m =
      static_cast<float>(std::sqrt(max_r_sq) + kBoundSphereFloatPadM);
}

FieldInstance3D MakeFieldInstance(const Mat4& model_m,
                                  const Vec3d* local_min = nullptr,
                                  const Vec3d* local_max = nullptr) noexcept {
  FieldInstance3D inst;
  for (size_t i = 0; i < 16u; ++i) {
    inst.model_matrix[i] = static_cast<float>(model_m[i]);
  }
  const Vec3d c0{model_m[0], model_m[1], model_m[2]};
  const Vec3d c1{model_m[4], model_m[5], model_m[6]};
  const Vec3d c2{model_m[8], model_m[9], model_m[10]};
  const Vec3d cof0 = Vec3Cross(c1, c2);
  const Vec3d cof1 = Vec3Cross(c2, c0);
  const Vec3d cof2 = Vec3Cross(c0, c1);
  const double det = Vec3Dot(c0, cof0);
  const double inv_det = (std::abs(det) > kDetEps) ? (1.0 / det) : 1.0;
  inst.normal_matrix = {
      static_cast<float>(cof0[0] * inv_det),
      static_cast<float>(cof0[1] * inv_det),
      static_cast<float>(cof0[2] * inv_det),
      0.0f,
      static_cast<float>(cof1[0] * inv_det),
      static_cast<float>(cof1[1] * inv_det),
      static_cast<float>(cof1[2] * inv_det),
      0.0f,
      static_cast<float>(cof2[0] * inv_det),
      static_cast<float>(cof2[1] * inv_det),
      static_cast<float>(cof2[2] * inv_det),
      0.0f,
      0.0f,
      0.0f,
      0.0f,
      1.0f,
  };
  if (local_min != nullptr && local_max != nullptr) {
    ComputeInstanceBoundingSphere(model_m, *local_min, *local_max, &inst);
  }
  return inst;
}

void ExpandBoundsWithBox(const Mat4& m, const Vec3d& bmin, const Vec3d& bmax,
                         Vec3d& out_min, Vec3d& out_max,
                         bool& has_bounds) noexcept {
  for (int ix = 0; ix < 2; ++ix) {
    for (int iy = 0; iy < 2; ++iy) {
      for (int iz = 0; iz < 2; ++iz) {
        const Vec3d corner{ix ? bmax[0] : bmin[0], iy ? bmax[1] : bmin[1],
                           iz ? bmax[2] : bmin[2]};
        const Vec3d wp = Mat4TransformPoint(m, corner);
        if (!std::isfinite(wp[0]) || !std::isfinite(wp[1]) ||
            !std::isfinite(wp[2])) {
          continue;
        }
        if (!has_bounds) {
          out_min = wp;
          out_max = wp;
          has_bounds = true;
        } else {
          for (size_t k = 0; k < 3u; ++k) {
            out_min[k] = std::min(out_min[k], wp[k]);
            out_max[k] = std::max(out_max[k], wp[k]);
          }
        }
      }
    }
  }
}

void RecomputeMeshBounds(FieldSceneMesh& mesh) noexcept {
  if (mesh.vertices.empty()) {
    mesh.bounds_min_m = {0.0f, 0.0f, 0.0f};
    mesh.bounds_max_m = {0.0f, 0.0f, 0.0f};
    return;
  }
  mesh.bounds_min_m = mesh.vertices[0].position_m;
  mesh.bounds_max_m = mesh.vertices[0].position_m;
  for (const auto& v : mesh.vertices) {
    for (size_t i = 0; i < 3u; ++i) {
      mesh.bounds_min_m[i] = std::min(mesh.bounds_min_m[i], v.position_m[i]);
      mesh.bounds_max_m[i] = std::max(mesh.bounds_max_m[i], v.position_m[i]);
    }
  }
  // Populate the single identity instance's world bounding sphere for
  // procedural and flat-baked scenes so frustum culling works uniformly.
  if (mesh.instances.size() == 1u && mesh.instances[0].bound_radius_m <= 0.0f) {
    const double cx = 0.5 * (mesh.bounds_min_m[0] + mesh.bounds_max_m[0]);
    const double cy = 0.5 * (mesh.bounds_min_m[1] + mesh.bounds_max_m[1]);
    const double cz = 0.5 * (mesh.bounds_min_m[2] + mesh.bounds_max_m[2]);
    const double hx = 0.5 * (mesh.bounds_max_m[0] - mesh.bounds_min_m[0]);
    const double hy = 0.5 * (mesh.bounds_max_m[1] - mesh.bounds_min_m[1]);
    const double hz = 0.5 * (mesh.bounds_max_m[2] - mesh.bounds_min_m[2]);
    mesh.instances[0].bound_cx = static_cast<float>(cx);
    mesh.instances[0].bound_cy = static_cast<float>(cy);
    mesh.instances[0].bound_cz = static_cast<float>(cz);
    mesh.instances[0].bound_radius_m = static_cast<float>(
        std::sqrt(hx * hx + hy * hy + hz * hz) + kBoundSphereFloatPadM);
  }
}

// ----------------------------------------------------------------------------
// Watertight QEM-Positioned Rossignac-Borrel Spatial Vertex Clustering LOD
// ----------------------------------------------------------------------------

struct FastU64Hash {
  size_t operator()(uint64_t x) const noexcept {
    x += kSplitMixMul;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return static_cast<size_t>(x ^ (x >> 31u));
  }
};

struct TriKey {
  uint32_t a{0};
  uint32_t b{0};
  uint32_t c{0};
  bool operator==(const TriKey& o) const noexcept {
    return a == o.a && b == o.b && c == o.c;
  }
};

struct TriKeyHash {
  size_t operator()(const TriKey& t) const noexcept {
    uint64_t h = static_cast<uint64_t>(t.a) * 0x9E3779B97F4A7C15ULL ^
                 (static_cast<uint64_t>(t.b) * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(t.c) * 0x94D049BB133111EBULL);
    h ^= (h >> 33u);
    return static_cast<size_t>(h);
  }
};

bool SolveSpd3x3(double a00, double a01, double a02, double a11, double a12,
                 double a22, double r0, double r1, double r2,
                 Vec3d* out) noexcept {
  if (!(a00 > kCholeskyMinDiag)) return false;
  const double l00 = std::sqrt(a00);
  const double l10 = a01 / l00;
  const double l20 = a02 / l00;
  const double d11 = a11 - l10 * l10;
  if (!(d11 > kCholeskyMinDiag)) return false;
  const double l11 = std::sqrt(d11);
  const double l21 = (a12 - l20 * l10) / l11;
  const double d22 = a22 - l20 * l20 - l21 * l21;
  if (!(d22 > kCholeskyMinDiag)) return false;
  const double l22 = std::sqrt(d22);

  const double y0 = r0 / l00;
  const double y1 = (r1 - l10 * y0) / l11;
  const double y2 = (r2 - l20 * y0 - l21 * y1) / l22;

  const double u2 = y2 / l22;
  const double u1 = (y1 - l21 * u2) / l11;
  const double u0 = (y0 - l10 * u1 - l20 * u2) / l00;
  if (!std::isfinite(u0) || !std::isfinite(u1) || !std::isfinite(u2)) {
    return false;
  }
  *out = {u0, u1, u2};
  return true;
}

struct ClusterCellAccum {
  double weight_sum{0.0};
  Vec3d pos_rel_sum{0.0, 0.0, 0.0};
  Vec3d vmin_rel{0.0, 0.0, 0.0};
  Vec3d vmax_rel{0.0, 0.0, 0.0};
  bool has_vert{false};

  // Symmetric 3x3 QEM matrix A and linear term b (shifted by grid origin).
  double a00{0.0};
  double a01{0.0};
  double a02{0.0};
  double a11{0.0};
  double a12{0.0};
  double a22{0.0};
  Vec3d qem_b{0.0, 0.0, 0.0};

  // Hemisphere-aligned normal accumulator (prevents opposite normals on thin
  // sheets from canceling to zero) and min dot for sharp-crease detection.
  Vec3d ref_normal{0.0, 0.0, 0.0};
  double ref_weight{-1.0};
  double min_normal_dot{1.0};
  Vec3d normal_sum{0.0, 0.0, 0.0};

  std::array<double, 2> uv_sum{0.0, 0.0};
  std::array<double, 4> color_sum{0.0, 0.0, 0.0, 0.0};

  void AddPlane(const Vec3d& n, double nd, double w) noexcept {
    a00 += w * n[0] * n[0];
    a01 += w * n[0] * n[1];
    a02 += w * n[0] * n[2];
    a11 += w * n[1] * n[1];
    a12 += w * n[1] * n[2];
    a22 += w * n[2] * n[2];
    qem_b[0] += w * nd * n[0];
    qem_b[1] += w * nd * n[1];
    qem_b[2] += w * nd * n[2];
  }
};

uint64_t QuantizeClusterCellKey(const Vec3d& p_rel, double inv_cell) noexcept {
  auto quant = [&](double v) -> uint64_t {
    const double scaled = std::floor(v * inv_cell);
    if (!std::isfinite(scaled) || scaled <= 0.0) return 0u;
    if (scaled >= static_cast<double>(kClusterCoordMax)) {
      return kClusterCoordMax;
    }
    return static_cast<uint64_t>(scaled);
  };
  return (quant(p_rel[0]) << kClusterKeyShiftX) |
         (quant(p_rel[1]) << kClusterKeyShiftY) | quant(p_rel[2]);
}

void RunVertexClusteringPass(const std::vector<FieldVertex3D>& vertices,
                             const std::vector<uint32_t>& indices,
                             const std::vector<double>& vert_weights,
                             const Vec3d& grid_origin, double cell_size_m,
                             std::vector<FieldVertex3D>& out_vertices,
                             std::vector<uint32_t>& out_indices) {
  out_vertices.clear();
  out_indices.clear();
  const double inv_cell = 1.0 / cell_size_m;

  std::unordered_map<uint64_t, uint32_t, FastU64Hash> cell_to_id;
  cell_to_id.reserve(std::min<size_t>(vertices.size(), 65536u));
  std::vector<ClusterCellAccum> cells;
  cells.reserve(std::min<size_t>(vertices.size(), 65536u));

  // Map each referenced vertex into its spatial grid cell.
  constexpr uint32_t kUnmapped = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> vert_to_cell(vertices.size(), kUnmapped);

  auto map_vertex = [&](uint32_t vi) -> uint32_t {
    uint32_t& mapped = vert_to_cell[vi];
    if (mapped != kUnmapped) return mapped;
    const FieldVertex3D& v = vertices[vi];
    const Vec3d p_rel{static_cast<double>(v.position_m[0]) - grid_origin[0],
                      static_cast<double>(v.position_m[1]) - grid_origin[1],
                      static_cast<double>(v.position_m[2]) - grid_origin[2]};
    const uint64_t key = QuantizeClusterCellKey(p_rel, inv_cell);
    auto [it, inserted] =
        cell_to_id.emplace(key, static_cast<uint32_t>(cells.size()));
    if (inserted) {
      cells.emplace_back();
    }
    const uint32_t cid = it->second;
    mapped = cid;

    ClusterCellAccum& c = cells[cid];
    const double w = vert_weights[vi];
    c.weight_sum += w;
    c.pos_rel_sum[0] += w * p_rel[0];
    c.pos_rel_sum[1] += w * p_rel[1];
    c.pos_rel_sum[2] += w * p_rel[2];
    if (!c.has_vert) {
      c.vmin_rel = p_rel;
      c.vmax_rel = p_rel;
      c.has_vert = true;
    } else {
      for (size_t k = 0; k < 3u; ++k) {
        c.vmin_rel[k] = std::min(c.vmin_rel[k], p_rel[k]);
        c.vmax_rel[k] = std::max(c.vmax_rel[k], p_rel[k]);
      }
    }

    const Vec3d vn{static_cast<double>(v.normal[0]),
                   static_cast<double>(v.normal[1]),
                   static_cast<double>(v.normal[2])};
    const double nlen =
        std::sqrt(vn[0] * vn[0] + vn[1] * vn[1] + vn[2] * vn[2]);
    if (std::isfinite(nlen) && nlen > kNormalEps) {
      const Vec3d un{vn[0] / nlen, vn[1] / nlen, vn[2] / nlen};
      if (c.ref_weight < 0.0) {
        c.ref_weight = w;
        c.ref_normal = un;
      } else {
        const double abs_dot = std::abs(Vec3Dot(un, c.ref_normal));
        c.min_normal_dot = std::min(c.min_normal_dot, abs_dot);
        if (w > c.ref_weight) {
          c.ref_weight = w;
          c.ref_normal = un;
        }
      }
      const double sign = (Vec3Dot(un, c.ref_normal) < 0.0) ? -1.0 : 1.0;
      c.normal_sum[0] += sign * w * un[0];
      c.normal_sum[1] += sign * w * un[1];
      c.normal_sum[2] += sign * w * un[2];
    }

    c.uv_sum[0] += w * static_cast<double>(v.uv[0]);
    c.uv_sum[1] += w * static_cast<double>(v.uv[1]);
    for (size_t k = 0; k < 4u; ++k) {
      c.color_sum[k] += w * static_cast<double>(v.color[k]);
    }
    return cid;
  };

  // Accumulate area-weighted triangle plane quadrics and emit surviving tris.
  struct SurvivingTri {
    uint32_t c0{0};
    uint32_t c1{0};
    uint32_t c2{0};
    Vec3d orig_normal{0.0, 0.0, 1.0};
  };
  std::unordered_map<TriKey, bool, TriKeyHash> seen_tris;
  seen_tris.reserve(std::min<size_t>(indices.size() / 3u, 65536u));
  std::vector<SurvivingTri> raw_tris;
  raw_tris.reserve(indices.size() / 6u);

  for (size_t t = 0; t + 2u < indices.size(); t += 3u) {
    const uint32_t i0 = indices[t];
    const uint32_t i1 = indices[t + 1u];
    const uint32_t i2 = indices[t + 2u];
    const uint32_t c0 = map_vertex(i0);
    const uint32_t c1 = map_vertex(i1);
    const uint32_t c2 = map_vertex(i2);

    const FieldVertex3D& v0 = vertices[i0];
    const FieldVertex3D& v1 = vertices[i1];
    const FieldVertex3D& v2 = vertices[i2];
    const Vec3d q0{static_cast<double>(v0.position_m[0]) - grid_origin[0],
                   static_cast<double>(v0.position_m[1]) - grid_origin[1],
                   static_cast<double>(v0.position_m[2]) - grid_origin[2]};
    const Vec3d e1{static_cast<double>(v1.position_m[0]) - v0.position_m[0],
                   static_cast<double>(v1.position_m[1]) - v0.position_m[1],
                   static_cast<double>(v1.position_m[2]) - v0.position_m[2]};
    const Vec3d e2{static_cast<double>(v2.position_m[0]) - v0.position_m[0],
                   static_cast<double>(v2.position_m[1]) - v0.position_m[1],
                   static_cast<double>(v2.position_m[2]) - v0.position_m[2]};
    const Vec3d cr = Vec3Cross(e1, e2);
    const double area2 =
        std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    Vec3d orig_n{0.0, 0.0, 1.0};
    if (std::isfinite(area2) && area2 > kClusterAreaEps) {
      orig_n = {cr[0] / area2, cr[1] / area2, cr[2] / area2};
      const double nd = Vec3Dot(orig_n, q0);
      cells[c0].AddPlane(orig_n, nd, area2);
      if (c1 != c0) cells[c1].AddPlane(orig_n, nd, area2);
      if (c2 != c0 && c2 != c1) cells[c2].AddPlane(orig_n, nd, area2);
    }

    if (c0 == c1 || c1 == c2 || c2 == c0) continue;
    uint32_t sa = c0;
    uint32_t sb = c1;
    uint32_t sc = c2;
    if (sa > sb) std::swap(sa, sb);
    if (sb > sc) std::swap(sb, sc);
    if (sa > sb) std::swap(sa, sb);
    if (seen_tris.emplace(TriKey{sa, sb, sc}, true).second) {
      raw_tris.push_back(SurvivingTri{c0, c1, c2, orig_n});
    }
  }

  if (raw_tris.empty()) return;

  // Solve each surviving spatial cell's exact QEM position and smooth attributes
  // once so every triangle sharing a cell shares the exact same 3D vertex
  // position (watertight) while sharp creases split normals cleanly.
  std::vector<uint8_t> cell_used(cells.size(), 0u);
  for (const auto& tri : raw_tris) {
    cell_used[tri.c0] = 1u;
    cell_used[tri.c1] = 1u;
    cell_used[tri.c2] = 1u;
  }

  std::vector<FieldVertex3D> cell_base_vert(cells.size());
  std::vector<uint8_t> cell_is_crease(cells.size(), 0u);
  const double clamp_tol = kQemClampTolCellFrac * cell_size_m;

  for (size_t cid = 0; cid < cells.size(); ++cid) {
    if (cell_used[cid] == 0u) continue;
    const ClusterCellAccum& c = cells[cid];
    const double inv_w = (c.weight_sum > 0.0) ? (1.0 / c.weight_sum) : 0.0;
    const Vec3d x_bar{c.pos_rel_sum[0] * inv_w, c.pos_rel_sum[1] * inv_w,
                      c.pos_rel_sum[2] * inv_w};
    Vec3d x_rel = x_bar;

    const double trace = c.a00 + c.a11 + c.a22;
    if (trace > kQemMinTrace) {
      const double lambda = kQemRegFactor * trace;
      const double ax0 = c.a00 * x_bar[0] + c.a01 * x_bar[1] + c.a02 * x_bar[2];
      const double ax1 = c.a01 * x_bar[0] + c.a11 * x_bar[1] + c.a12 * x_bar[2];
      const double ax2 = c.a02 * x_bar[0] + c.a12 * x_bar[1] + c.a22 * x_bar[2];
      Vec3d u{};
      if (SolveSpd3x3(c.a00 + lambda, c.a01, c.a02, c.a11 + lambda, c.a12,
                      c.a22 + lambda, c.qem_b[0] - ax0, c.qem_b[1] - ax1,
                      c.qem_b[2] - ax2, &u)) {
        const Vec3d cand{x_bar[0] + u[0], x_bar[1] + u[1], x_bar[2] + u[2]};
        if (cand[0] >= c.vmin_rel[0] - clamp_tol &&
            cand[0] <= c.vmax_rel[0] + clamp_tol &&
            cand[1] >= c.vmin_rel[1] - clamp_tol &&
            cand[1] <= c.vmax_rel[1] + clamp_tol &&
            cand[2] >= c.vmin_rel[2] - clamp_tol &&
            cand[2] <= c.vmax_rel[2] + clamp_tol) {
          for (size_t k = 0; k < 3u; ++k) {
            x_rel[k] = std::clamp(cand[k], c.vmin_rel[k], c.vmax_rel[k]);
          }
        }
      }
    }

    FieldVertex3D& out_v = cell_base_vert[cid];
    out_v.position_m = {static_cast<float>(grid_origin[0] + x_rel[0]),
                        static_cast<float>(grid_origin[1] + x_rel[1]),
                        static_cast<float>(grid_origin[2] + x_rel[2])};

    const double nsum_len = std::sqrt(c.normal_sum[0] * c.normal_sum[0] +
                                      c.normal_sum[1] * c.normal_sum[1] +
                                      c.normal_sum[2] * c.normal_sum[2]);
    if (std::isfinite(nsum_len) && nsum_len > kNormalEps) {
      out_v.normal = {static_cast<float>(c.normal_sum[0] / nsum_len),
                      static_cast<float>(c.normal_sum[1] / nsum_len),
                      static_cast<float>(c.normal_sum[2] / nsum_len)};
    } else if (c.ref_weight >= 0.0) {
      out_v.normal = {static_cast<float>(c.ref_normal[0]),
                      static_cast<float>(c.ref_normal[1]),
                      static_cast<float>(c.ref_normal[2])};
    } else {
      out_v.normal = {0.0f, 0.0f, 1.0f};
    }

    out_v.uv = {static_cast<float>(c.uv_sum[0] * inv_w),
                static_cast<float>(c.uv_sum[1] * inv_w)};
    for (size_t k = 0; k < 4u; ++k) {
      const float col = static_cast<float>(c.color_sum[k] * inv_w);
      out_v.color[k] = std::isfinite(col) ? std::clamp(col, 0.0f, 1.0f) : 1.0f;
    }
    cell_is_crease[cid] = (c.min_normal_dot < kCreaseCellMinNormalDot) ? 1u : 0u;
  }

  // Emit triangles, sharing smooth vertices where cell normals agree with the
  // original CAD face normal and emitting split-normal vertices (exact same
  // watertight 3D position + exact unperturbed CAD face normal) on creases.
  std::vector<uint32_t> cell_smooth_out(cells.size(), kUnmapped);
  std::unordered_map<uint64_t, uint32_t, FastU64Hash> crease_vert_out;
  out_indices.reserve(raw_tris.size() * 3u);
  out_vertices.reserve(std::min<size_t>(cells.size() * 2u, raw_tris.size() * 3u));

  auto quant_normal_bits = [](const Vec3d& n) -> uint32_t {
    // Canonicalize hemisphere sign since the renderer shades two-sided.
    double nx = n[0];
    double ny = n[1];
    double nz = n[2];
    if (nx < -1e-4 || (std::abs(nx) <= 1e-4 && ny < -1e-4) ||
        (std::abs(nx) <= 1e-4 && std::abs(ny) <= 1e-4 && nz < 0.0)) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    auto q = [](double v) -> uint32_t {
      const int iv = std::clamp(
          static_cast<int>(std::lround((v + 1.0) * kCreaseNormalQuantScale)), 0,
          63);
      return static_cast<uint32_t>(iv);
    };
    return (q(nx) << 12u) | (q(ny) << 6u) | q(nz);
  };

  for (const auto& tri : raw_tris) {
    const auto& p0 = cell_base_vert[tri.c0].position_m;
    const auto& p1 = cell_base_vert[tri.c1].position_m;
    const auto& p2 = cell_base_vert[tri.c2].position_m;
    const Vec3d e1{static_cast<double>(p1[0]) - p0[0],
                   static_cast<double>(p1[1]) - p0[1],
                   static_cast<double>(p1[2]) - p0[2]};
    const Vec3d e2{static_cast<double>(p2[0]) - p0[0],
                   static_cast<double>(p2[1]) - p0[1],
                   static_cast<double>(p2[2]) - p0[2]};
    const Vec3d cr = Vec3Cross(e1, e2);
    const double area2 =
        std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    if (!std::isfinite(area2) || area2 <= kClusterOutputTriAreaEps) {
      continue;
    }
    const Vec3d& fn = tri.orig_normal;
    const uint32_t n_bits = quant_normal_bits(fn);

    const std::array<uint32_t, 3> tri_c = {tri.c0, tri.c1, tri.c2};
    for (uint32_t cid : tri_c) {
      const FieldVertex3D& bv = cell_base_vert[cid];
      const double align = std::abs(bv.normal[0] * fn[0] +
                                    bv.normal[1] * fn[1] +
                                    bv.normal[2] * fn[2]);
      if (cell_is_crease[cid] == 0u && align >= kCreaseFaceNormalAlignCos) {
        uint32_t& oid = cell_smooth_out[cid];
        if (oid == kUnmapped) {
          oid = static_cast<uint32_t>(out_vertices.size());
          out_vertices.push_back(bv);
        }
        out_indices.push_back(oid);
      } else {
        const uint64_t ckey =
            (static_cast<uint64_t>(cid) << 18u) | static_cast<uint64_t>(n_bits);
        auto [it, inserted] =
            crease_vert_out.emplace(ckey, static_cast<uint32_t>(out_vertices.size()));
        if (inserted) {
          FieldVertex3D sv = bv;
          sv.normal = {static_cast<float>(fn[0]), static_cast<float>(fn[1]),
                       static_cast<float>(fn[2])};
          out_vertices.push_back(sv);
        }
        out_indices.push_back(it->second);
      }
    }
  }
}

bool DecimateMeshVertexClusteringInternal(
    std::vector<FieldVertex3D>& vertices, std::vector<uint32_t>& indices,
    const VertexClusteringOptions& options, const Vec3d* grid_origin_override,
    std::string* error) {
  if (vertices.empty() || indices.size() < 3u || (indices.size() % 3u) != 0u) {
    if (error) *error = "lod: mesh has empty or non-triangle index buffer";
    return false;
  }
  const bool has_explicit_cell =
      (options.cell_size_m > 0.0 && std::isfinite(options.cell_size_m));
  if (options.target_triangles == 0u && !has_explicit_cell) {
    if (error) {
      *error = "lod: specify positive target_triangles or cell_size_m";
    }
    return false;
  }
  if (options.cell_size_m < 0.0 ||
      (options.cell_size_m != 0.0 && !std::isfinite(options.cell_size_m))) {
    if (error) *error = "lod: cell_size_m must be finite and non-negative";
    return false;
  }

  const size_t input_tris = indices.size() / 3u;
  if (!has_explicit_cell && input_tris <= options.target_triangles) {
    return true;
  }

  // Validate indices, measure exact bounding box, surface area & vertex weights.
  std::vector<double> vert_weights(vertices.size(), 0.0);
  Vec3d bmin{0.0, 0.0, 0.0};
  Vec3d bmax{0.0, 0.0, 0.0};
  bool has_b = false;
  double total_area_m2 = 0.0;

  for (size_t t = 0; t < indices.size(); t += 3u) {
    const uint32_t i0 = indices[t];
    const uint32_t i1 = indices[t + 1u];
    const uint32_t i2 = indices[t + 2u];
    if (i0 >= vertices.size() || i1 >= vertices.size() ||
        i2 >= vertices.size()) {
      if (error) *error = "lod: triangle index out of vertex bounds";
      return false;
    }
    const std::array<uint32_t, 3> tri = {i0, i1, i2};
    for (uint32_t vi : tri) {
      const auto& p = vertices[vi].position_m;
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
          !std::isfinite(p[2])) {
        if (error) *error = "lod: non-finite vertex position";
        return false;
      }
      if (!has_b) {
        bmin = {p[0], p[1], p[2]};
        bmax = bmin;
        has_b = true;
      } else {
        for (size_t k = 0; k < 3u; ++k) {
          bmin[k] = std::min(bmin[k], static_cast<double>(p[k]));
          bmax[k] = std::max(bmax[k], static_cast<double>(p[k]));
        }
      }
    }
    const Vec3d e1{
        static_cast<double>(vertices[i1].position_m[0]) -
            vertices[i0].position_m[0],
        static_cast<double>(vertices[i1].position_m[1]) -
            vertices[i0].position_m[1],
        static_cast<double>(vertices[i1].position_m[2]) -
            vertices[i0].position_m[2],
    };
    const Vec3d e2{
        static_cast<double>(vertices[i2].position_m[0]) -
            vertices[i0].position_m[0],
        static_cast<double>(vertices[i2].position_m[1]) -
            vertices[i0].position_m[1],
        static_cast<double>(vertices[i2].position_m[2]) -
            vertices[i0].position_m[2],
    };
    const Vec3d cr = Vec3Cross(e1, e2);
    const double area2 =
        std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    if (std::isfinite(area2) && area2 > 0.0) {
      total_area_m2 += 0.5 * area2;
      vert_weights[i0] += area2;
      vert_weights[i1] += area2;
      vert_weights[i2] += area2;
    }
  }

  const double dx = bmax[0] - bmin[0];
  const double dy = bmax[1] - bmin[1];
  const double dz = bmax[2] - bmin[2];
  const double diag_m = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (!(diag_m > kClusterMinDiagM)) {
    return true;
  }

  double weight_sum = 0.0;
  size_t weight_cnt = 0;
  for (double w : vert_weights) {
    if (w > 0.0) {
      weight_sum += w;
      ++weight_cnt;
    }
  }
  const double floor_w =
      (weight_cnt > 0)
          ? (kClusterMinVertexWeightFrac *
             (weight_sum / static_cast<double>(weight_cnt)))
          : 1.0;
  for (double& w : vert_weights) {
    if (!(w > floor_w)) w = floor_w;
  }

  const Vec3d grid_origin = (grid_origin_override != nullptr)
                                ? *grid_origin_override
                                : bmin;

  std::vector<FieldVertex3D> best_verts;
  std::vector<uint32_t> best_indices;

  if (has_explicit_cell) {
    RunVertexClusteringPass(vertices, indices, vert_weights, grid_origin,
                            options.cell_size_m, best_verts, best_indices);
    if (best_indices.size() >= 3u) {
      vertices = std::move(best_verts);
      indices = std::move(best_indices);
    }
    return true;
  }

  const double max_cell = std::max(
      kClusterMinCellSizeM,
      std::min(kClusterMaxCellSizeM, kClusterMaxCellDiagFrac * diag_m));
  const double eff_area =
      std::max(total_area_m2, kClusterMinAreaDiagFrac * diag_m * diag_m);
  double cell_m = std::clamp(
      std::sqrt(kClusterCellAreaFactor * eff_area /
                static_cast<double>(options.target_triangles)),
      kClusterMinCellSizeM, max_cell);

  std::vector<FieldVertex3D> cand_verts;
  std::vector<uint32_t> cand_indices;
  for (int pass = 0; pass < kClusterMaxAdaptivePasses; ++pass) {
    RunVertexClusteringPass(vertices, indices, vert_weights, grid_origin,
                            cell_m, cand_verts, cand_indices);
    const size_t out_tris = cand_indices.size() / 3u;
    if (out_tris >= kLodMinSurvivingTris && out_tris < input_tris) {
      best_verts = cand_verts;
      best_indices = cand_indices;
    }
    const bool overshoot =
        (out_tris > static_cast<size_t>(
                        static_cast<double>(options.target_triangles) *
                        kClusterRefineOvershootRatio));
    const bool undershoot =
        (out_tris < static_cast<size_t>(
                        static_cast<double>(options.target_triangles) *
                        kClusterRefineUndershootRatio) &&
         out_tris < kClusterRefineUndershootMaxTris &&
         input_tris >= kClusterRefineUndershootMinInputTris);
    if (!overshoot && !undershoot) {
      break;
    }
    const double scale =
        (out_tris > 0u)
            ? std::clamp(std::sqrt(static_cast<double>(out_tris) /
                                   static_cast<double>(options.target_triangles)),
                         kClusterRefineScaleMin, kClusterRefineScaleMax)
            : kClusterFallbackCellScale;
    const double next_cell =
        std::clamp(cell_m * scale, kClusterMinCellSizeM, max_cell);
    if (std::abs(next_cell - cell_m) <= kClusterRefineMinChangeFrac * cell_m) {
      break;
    }
    cell_m = next_cell;
  }

  // Never collapse a valid non-trivial mesh down to nothing.
  if (best_indices.size() / 3u < kLodMinSurvivingTris &&
      input_tris >= kLodMinSurvivingTris) {
    const double safe_cell =
        std::max(kClusterMinCellSizeM, cell_m * kClusterFallbackCellScale);
    RunVertexClusteringPass(vertices, indices, vert_weights, grid_origin,
                            safe_cell, cand_verts, cand_indices);
    if (cand_indices.size() / 3u >= kLodMinSurvivingTris &&
        cand_indices.size() / 3u < input_tris) {
      best_verts = std::move(cand_verts);
      best_indices = std::move(cand_indices);
    }
  }

  if (best_indices.size() >= 3u && best_indices.size() < indices.size()) {
    vertices = std::move(best_verts);
    indices = std::move(best_indices);
  }
  return true;
}

// ----------------------------------------------------------------------------
// Procedural 3D PBR Field Mesh Builder Helpers
// ----------------------------------------------------------------------------

struct ProceduralMeshBuilder {
  FieldSceneMesh mesh;
  std::unordered_map<uint32_t, std::vector<uint32_t>> indices_by_mat;

  uint32_t AddMaterial(FieldMaterial3D mat) {
    const uint32_t idx = static_cast<uint32_t>(mesh.materials.size());
    mesh.materials.push_back(std::move(mat));
    return idx;
  }

  void AddQuad(uint32_t mat_idx, const Vec3d& p0, const Vec3d& p1,
               const Vec3d& p2, const Vec3d& p3, const Vec3d& normal,
               std::array<float, 2> uv0, std::array<float, 2> uv1,
               std::array<float, 2> uv2, std::array<float, 2> uv3,
               const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f}) {
    const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
    const std::array<float, 3> nf = {static_cast<float>(normal[0]),
                                     static_cast<float>(normal[1]),
                                     static_cast<float>(normal[2])};
    auto push_v = [&](const Vec3d& p, std::array<float, 2> uv) {
      mesh.vertices.push_back(FieldVertex3D{
          .position_m = {static_cast<float>(p[0]), static_cast<float>(p[1]),
                         static_cast<float>(p[2])},
          .normal = nf,
          .uv = uv,
          .color = color,
      });
    };
    push_v(p0, uv0);
    push_v(p1, uv1);
    push_v(p2, uv2);
    push_v(p3, uv3);

    auto& idx = indices_by_mat[mat_idx];
    idx.push_back(base + 0u);
    idx.push_back(base + 1u);
    idx.push_back(base + 2u);
    idx.push_back(base + 0u);
    idx.push_back(base + 2u);
    idx.push_back(base + 3u);
  }

  void AddBox(uint32_t mat_idx, double x0, double x1, double y0, double y1,
              double z0, double z1,
              const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f},
              bool include_bottom = false) {
    if (x1 <= x0 || y1 <= y0 || z1 <= z0) return;
    const float dx = static_cast<float>(x1 - x0);
    const float dy = static_cast<float>(y1 - y0);
    const float dz = static_cast<float>(z1 - z0);
    // -X
    AddQuad(mat_idx, {x0, y1, z0}, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1},
            {-1.0, 0.0, 0.0}, {0.0f, 0.0f}, {dy, 0.0f}, {dy, dz}, {0.0f, dz},
            color);
    // +X
    AddQuad(mat_idx, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {x1, y0, z1},
            {1.0, 0.0, 0.0}, {0.0f, 0.0f}, {dy, 0.0f}, {dy, dz}, {0.0f, dz},
            color);
    // -Y
    AddQuad(mat_idx, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1},
            {0.0, -1.0, 0.0}, {0.0f, 0.0f}, {dx, 0.0f}, {dx, dz}, {0.0f, dz},
            color);
    // +Y
    AddQuad(mat_idx, {x1, y1, z0}, {x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1},
            {0.0, 1.0, 0.0}, {0.0f, 0.0f}, {dx, 0.0f}, {dx, dz}, {0.0f, dz},
            color);
    // +Z (top)
    AddQuad(mat_idx, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
            {0.0, 0.0, 1.0}, {0.0f, 0.0f}, {dx, 0.0f}, {dx, dy}, {0.0f, dy},
            color);
    if (include_bottom) {
      AddQuad(mat_idx, {x0, y1, z0}, {x1, y1, z0}, {x1, y0, z0}, {x0, y0, z0},
              {0.0, 0.0, -1.0}, {0.0f, 0.0f}, {dx, 0.0f}, {dx, dy}, {0.0f, dy},
              color);
    }
  }

  void AddSphere(uint32_t mat_idx, double cx, double cy, double cz,
                 double radius_m, int lat_segs, int lon_segs) {
    const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
    for (int iy = 0; iy <= lat_segs; ++iy) {
      const double phi =
          std::numbers::pi * static_cast<double>(iy) / static_cast<double>(lat_segs);
      const double sp = std::sin(phi);
      const double cp = std::cos(phi);
      for (int ix = 0; ix <= lon_segs; ++ix) {
        const double theta = 2.0 * std::numbers::pi * static_cast<double>(ix) /
                             static_cast<double>(lon_segs);
        const double nx = sp * std::cos(theta);
        const double ny = sp * std::sin(theta);
        const double nz = cp;
        mesh.vertices.push_back(FieldVertex3D{
            .position_m = {static_cast<float>(cx + radius_m * nx),
                           static_cast<float>(cy + radius_m * ny),
                           static_cast<float>(cz + radius_m * nz)},
            .normal = {static_cast<float>(nx), static_cast<float>(ny),
                       static_cast<float>(nz)},
            .uv = {static_cast<float>(ix) / static_cast<float>(lon_segs),
                   static_cast<float>(iy) / static_cast<float>(lat_segs)},
            .color = {1.0f, 1.0f, 1.0f, 1.0f},
        });
      }
    }
    const uint32_t stride = static_cast<uint32_t>(lon_segs + 1);
    auto& idx = indices_by_mat[mat_idx];
    for (int iy = 0; iy < lat_segs; ++iy) {
      for (int ix = 0; ix < lon_segs; ++ix) {
        const uint32_t a = base + static_cast<uint32_t>(iy) * stride +
                           static_cast<uint32_t>(ix);
        const uint32_t b = a + 1u;
        const uint32_t c = a + stride;
        const uint32_t d = c + 1u;
        idx.push_back(a);
        idx.push_back(c);
        idx.push_back(b);
        idx.push_back(b);
        idx.push_back(c);
        idx.push_back(d);
      }
    }
  }

  FieldSceneMesh Finalize() {
    mesh.indices.clear();
    mesh.submeshes.clear();
    mesh.instances = {FieldInstance3D{}};
    // Emit opaque submeshes first, then translucent (alpha_blend) submeshes.
    for (int pass = 0; pass < 2; ++pass) {
      const bool want_blend = (pass == 1);
      for (uint32_t m = 0; m < mesh.materials.size(); ++m) {
        if (mesh.materials[m].alpha_blend != want_blend) continue;
        const auto it = indices_by_mat.find(m);
        if (it == indices_by_mat.end() || it->second.empty()) continue;
        const uint32_t first = static_cast<uint32_t>(mesh.indices.size());
        mesh.indices.insert(mesh.indices.end(), it->second.begin(),
                            it->second.end());
        mesh.submeshes.push_back(FieldSubmesh3D{
            .first_index = first,
            .index_count = static_cast<uint32_t>(it->second.size()),
            .material_index = m,
            .first_instance = 0u,
            .instance_count = 1u,
        });
      }
    }
    mesh.total_instanced_triangles = mesh.indices.size() / 3u;
    mesh.is_procedural = true;
    RecomputeMeshBounds(mesh);
    return std::move(mesh);
  }
};

}  // namespace

bool DecimateMeshVertexClustering(std::vector<FieldVertex3D>& vertices,
                                  std::vector<uint32_t>& indices,
                                  const VertexClusteringOptions& options,
                                  std::string* error) {
  return DecimateMeshVertexClusteringInternal(vertices, indices, options,
                                              /*grid_origin_override=*/nullptr,
                                              error);
}

bool LoadGlbFromBytes(std::span<const uint8_t> bytes,
                      const GlbLoadOptions& options, FieldSceneMesh* out,
                      std::string* error) {
  if (!out) {
    if (error) *error = "glb: null output mesh pointer";
    return false;
  }
  if (bytes.size() < kGlbHeaderBytes) {
    if (error) *error = "glb: file smaller than 12-byte GLB header";
    return false;
  }
  if (bytes.size() > kMaxGlbFileBytes) {
    if (error) *error = "glb: file exceeds maximum 128 MiB limit";
    return false;
  }

  const uint32_t magic = ReadLeU32(bytes, 0u);
  const uint32_t version = ReadLeU32(bytes, 4u);
  const uint32_t total_len = ReadLeU32(bytes, 8u);
  if (magic != kGlbMagic) {
    if (error) *error = "glb: invalid magic header (expected 'glTF')";
    return false;
  }
  if (version != kGlbVersion2) {
    if (error) *error = "glb: unsupported version (expected glTF 2.0)";
    return false;
  }
  if (total_len < kGlbHeaderBytes || total_len > bytes.size()) {
    if (error) *error = "glb: truncated buffer (header length exceeds file size)";
    return false;
  }

  std::span<const uint8_t> json_chunk;
  std::span<const uint8_t> bin_chunk;
  bool found_json = false;
  bool found_bin = false;

  size_t offset = kGlbHeaderBytes;
  while (offset < total_len) {
    if (total_len - offset < kGlbChunkHeaderBytes) {
      if (error) *error = "glb: truncated chunk header";
      return false;
    }
    const uint32_t chunk_len = ReadLeU32(bytes, offset);
    const uint32_t chunk_type = ReadLeU32(bytes, offset + 4u);
    offset += kGlbChunkHeaderBytes;
    if (chunk_len > total_len - offset) {
      if (error) *error = "glb: chunk length exceeds container bounds";
      return false;
    }
    const auto payload = bytes.subspan(offset, chunk_len);
    if (chunk_type == kGlbChunkTypeJson) {
      if (found_json) {
        if (error) *error = "glb: duplicate JSON chunk";
        return false;
      }
      json_chunk = payload;
      found_json = true;
    } else if (chunk_type == kGlbChunkTypeBin) {
      if (!found_bin) {
        bin_chunk = payload;
        found_bin = true;
      }
    }
    offset += chunk_len;
  }

  if (!found_json || json_chunk.empty()) {
    if (error) *error = "glb: missing JSON chunk";
    return false;
  }

  const std::string_view json_view(
      reinterpret_cast<const char*>(json_chunk.data()), json_chunk.size());
  const nlohmann::json doc =
      nlohmann::json::parse(json_view.begin(), json_view.end(), nullptr,
                            /*allow_exceptions=*/false);
  if (doc.is_discarded() || !doc.is_object()) {
    if (error) *error = "glb: invalid JSON chunk";
    return false;
  }

  // Detect optional Z-up override in asset.extras.
  bool preserve_z_up = options.preserve_z_up;
  if (doc.contains("asset") && doc["asset"].is_object() &&
      doc["asset"].contains("extras") && doc["asset"]["extras"].is_object()) {
    const auto& extras = doc["asset"]["extras"];
    if (extras.contains("z_up") && extras["z_up"].is_boolean() &&
        extras["z_up"].get<bool>()) {
      preserve_z_up = true;
    }
    if (extras.contains("upAxis") && extras["upAxis"].is_string()) {
      const std::string axis = extras["upAxis"].get<std::string>();
      if (axis == "Z" || axis == "z" || axis == "+Z") {
        preserve_z_up = true;
      }
    }
    if (extras.contains("coordinateSystem") &&
        extras["coordinateSystem"].is_string() &&
        extras["coordinateSystem"].get<std::string>() == "z_up") {
      preserve_z_up = true;
    }
  }

  // Resolve buffers (BIN chunk or embedded data: URIs; reject external paths).
  std::vector<std::vector<uint8_t>> owned_buffers;
  std::vector<std::span<const uint8_t>> buffers;
  if (doc.contains("buffers") && doc["buffers"].is_array()) {
    owned_buffers.resize(doc["buffers"].size());
    buffers.reserve(doc["buffers"].size());
    for (size_t bi = 0; bi < doc["buffers"].size(); ++bi) {
      const auto& b = doc["buffers"][bi];
      if (!b.is_object() || !b.contains("byteLength") ||
          !b["byteLength"].is_number_integer()) {
        if (error) *error = "glb: malformed buffer descriptor";
        return false;
      }
      const int64_t declared_len = b["byteLength"].get<int64_t>();
      if (declared_len < 0) {
        if (error) *error = "glb: negative buffer byteLength";
        return false;
      }
      if (!b.contains("uri") || b["uri"].is_null()) {
        if (bi != 0u || !found_bin) {
          if (error) *error = "glb: missing embedded BIN chunk for buffer";
          return false;
        }
        if (static_cast<uint64_t>(declared_len) > bin_chunk.size()) {
          if (error) *error = "glb: buffer byteLength exceeds BIN chunk size";
          return false;
        }
        buffers.push_back(bin_chunk);
      } else if (b["uri"].is_string()) {
        const std::string uri = b["uri"].get<std::string>();
        if (!DecodeBase64DataUri(uri, nullptr, &owned_buffers[bi])) {
          if (error) {
            *error = "glb: unsupported external or invalid buffer URI";
          }
          return false;
        }
        if (static_cast<uint64_t>(declared_len) > owned_buffers[bi].size()) {
          if (error) *error = "glb: decoded data URI shorter than byteLength";
          return false;
        }
        buffers.push_back(owned_buffers[bi]);
      } else {
        if (error) *error = "glb: invalid buffer uri type";
        return false;
      }
    }
  }

  FieldSceneMesh result;

  // Extract embedded images & textures.
  std::vector<int32_t> image_to_tex_index;
  if (doc.contains("images") && doc["images"].is_array()) {
    image_to_tex_index.assign(doc["images"].size(), -1);
    for (size_t ii = 0; ii < doc["images"].size(); ++ii) {
      const auto& img = doc["images"][ii];
      if (!img.is_object()) continue;
      FieldTextureImage tex;
      if (img.contains("bufferView") && img["bufferView"].is_number_integer()) {
        const int bv_idx = img["bufferView"].get<int>();
        if (!doc.contains("bufferViews") || !doc["bufferViews"].is_array() ||
            bv_idx < 0 ||
            static_cast<size_t>(bv_idx) >= doc["bufferViews"].size()) {
          if (error) *error = "glb: image bufferView out of range";
          return false;
        }
        const auto& bv = doc["bufferViews"][static_cast<size_t>(bv_idx)];
        const int buf_idx = bv.value("buffer", -1);
        const int64_t off = bv.value("byteOffset", int64_t{0});
        const int64_t len = bv.value("byteLength", int64_t{-1});
        if (buf_idx < 0 || static_cast<size_t>(buf_idx) >= buffers.size() ||
            off < 0 || len <= 0 ||
            static_cast<uint64_t>(off) > buffers[static_cast<size_t>(buf_idx)].size() ||
            static_cast<uint64_t>(len) >
                buffers[static_cast<size_t>(buf_idx)].size() -
                    static_cast<uint64_t>(off)) {
          if (error) *error = "glb: image bufferView out of bounds";
          return false;
        }
        const auto span = buffers[static_cast<size_t>(buf_idx)].subspan(
            static_cast<size_t>(off), static_cast<size_t>(len));
        tex.mime_type = img.value("mimeType", std::string("image/png"));
        tex.encoded_bytes.assign(span.begin(), span.end());
      } else if (img.contains("uri") && img["uri"].is_string()) {
        const std::string uri = img["uri"].get<std::string>();
        if (!DecodeBase64DataUri(uri, &tex.mime_type, &tex.encoded_bytes)) {
          continue;  // Ignore external image URIs gracefully.
        }
      }
      if (!tex.encoded_bytes.empty()) {
        image_to_tex_index[ii] = static_cast<int32_t>(result.textures.size());
        result.textures.push_back(std::move(tex));
      }
    }
  }

  // Parse materials (index 0 reserved as default material if none specified).
  if (doc.contains("materials") && doc["materials"].is_array() &&
      !doc["materials"].empty()) {
    result.materials.reserve(doc["materials"].size() + 1u);
    for (const auto& mj : doc["materials"]) {
      FieldMaterial3D mat;
      if (mj.is_object()) {
        mat.name = mj.value("name", std::string());
        mat.double_sided = mj.value("doubleSided", false);
        mat.alpha_blend = (mj.value("alphaMode", std::string("OPAQUE")) == "BLEND");
        if (mj.contains("emissiveFactor") && mj["emissiveFactor"].is_array() &&
            mj["emissiveFactor"].size() == 3u) {
          for (size_t i = 0; i < 3u; ++i) {
            if (mj["emissiveFactor"][i].is_number()) {
              const float v = mj["emissiveFactor"][i].get<float>();
              if (std::isfinite(v)) mat.emissive[i] = std::max(0.0f, v);
            }
          }
        }
        if (mj.contains("pbrMetallicRoughness") &&
            mj["pbrMetallicRoughness"].is_object()) {
          const auto& pbr = mj["pbrMetallicRoughness"];
          if (pbr.contains("baseColorFactor") &&
              pbr["baseColorFactor"].is_array() &&
              pbr["baseColorFactor"].size() == 4u) {
            for (size_t i = 0; i < 4u; ++i) {
              if (!pbr["baseColorFactor"][i].is_number()) {
                if (error) *error = "glb: non-numeric baseColorFactor";
                return false;
              }
              const float v = pbr["baseColorFactor"][i].get<float>();
              if (!std::isfinite(v)) {
                if (error) *error = "glb: non-finite baseColorFactor";
                return false;
              }
              mat.base_color[i] = std::clamp(v, 0.0f, 1.0f);
            }
          } else {
            mat.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
          }
          if (pbr.contains("metallicFactor") &&
              pbr["metallicFactor"].is_number()) {
            const float m = pbr["metallicFactor"].get<float>();
            if (std::isfinite(m)) mat.metallic = std::clamp(m, 0.0f, 1.0f);
          } else {
            mat.metallic = 0.25f;
          }
          if (pbr.contains("roughnessFactor") &&
              pbr["roughnessFactor"].is_number()) {
            const float r = pbr["roughnessFactor"].get<float>();
            if (std::isfinite(r)) mat.roughness = std::clamp(r, 0.04f, 1.0f);
          } else {
            mat.roughness = 0.70f;
          }
          if (pbr.contains("baseColorTexture") &&
              pbr["baseColorTexture"].is_object() &&
              pbr["baseColorTexture"].contains("index") &&
              pbr["baseColorTexture"]["index"].is_number_integer()) {
            const int tex_idx = pbr["baseColorTexture"]["index"].get<int>();
            if (doc.contains("textures") && doc["textures"].is_array() &&
                tex_idx >= 0 &&
                static_cast<size_t>(tex_idx) < doc["textures"].size()) {
              const auto& tj = doc["textures"][static_cast<size_t>(tex_idx)];
              if (tj.is_object() && tj.contains("source") &&
                  tj["source"].is_number_integer()) {
                const int img_idx = tj["source"].get<int>();
                if (img_idx >= 0 &&
                    static_cast<size_t>(img_idx) < image_to_tex_index.size()) {
                  mat.base_color_texture_index =
                      image_to_tex_index[static_cast<size_t>(img_idx)];
                }
              }
            }
          }
        }
      }
      result.materials.push_back(std::move(mat));
    }
  }
  const uint32_t default_material_idx = static_cast<uint32_t>(result.materials.size());
  result.materials.push_back(FieldMaterial3D{
      .name = "default",
      .base_color = {0.72f, 0.74f, 0.78f, 1.0f},
      .metallic = 0.15f,
      .roughness = 0.72f,
  });

  if (!doc.contains("meshes") || !doc["meshes"].is_array() ||
      doc["meshes"].empty()) {
    if (error) *error = "glb: no meshes defined in glTF document";
    return false;
  }

  // 1. Traverse scene graph to collect all (mesh_idx, world_m) occurrences.
  struct NodeMeshRef {
    int mesh_idx{0};
    Mat4 world_m{};
  };
  std::vector<NodeMeshRef> node_refs;

  auto visit_node = [&](auto&& self, int node_idx, const Mat4& parent_m,
                        int depth) -> bool {
    if (depth > kMaxGlbNodeDepth) {
      if (error) *error = "glb: node hierarchy exceeds maximum depth (cycle?)";
      return false;
    }
    if (!doc.contains("nodes") || !doc["nodes"].is_array() || node_idx < 0 ||
        static_cast<size_t>(node_idx) >= doc["nodes"].size()) {
      if (error) *error = "glb: node index out of range";
      return false;
    }
    const auto& nj = doc["nodes"][static_cast<size_t>(node_idx)];
    if (!nj.is_object()) {
      if (error) *error = "glb: malformed node entry";
      return false;
    }
    Mat4 local_m = Mat4Identity();
    if (!ReadNodeLocalTransform(nj, &local_m, error)) return false;
    const Mat4 world_m = Mat4Mul(parent_m, local_m);

    if (nj.contains("mesh") && nj["mesh"].is_number_integer()) {
      const int mi = nj["mesh"].get<int>();
      if (mi < 0 || static_cast<size_t>(mi) >= doc["meshes"].size()) {
        if (error) *error = "glb: mesh index out of range";
        return false;
      }
      if (node_refs.size() >= kMaxGlbInstances) {
        if (error) *error = "glb: scene exceeds maximum instance count";
        return false;
      }
      node_refs.push_back(NodeMeshRef{mi, world_m});
    }
    if (nj.contains("children") && nj["children"].is_array()) {
      for (const auto& ch : nj["children"]) {
        if (!ch.is_number_integer()) {
          if (error) *error = "glb: non-integer node child index";
          return false;
        }
        if (!self(self, ch.get<int>(), world_m, depth + 1)) return false;
      }
    }
    return true;
  };

  bool traversed_scene = false;
  if (doc.contains("scenes") && doc["scenes"].is_array() &&
      !doc["scenes"].empty()) {
    const int scene_idx = doc.value("scene", 0);
    if (scene_idx < 0 ||
        static_cast<size_t>(scene_idx) >= doc["scenes"].size()) {
      if (error) *error = "glb: default scene index out of range";
      return false;
    }
    const auto& sc = doc["scenes"][static_cast<size_t>(scene_idx)];
    if (sc.is_object() && sc.contains("nodes") && sc["nodes"].is_array()) {
      for (const auto& ni : sc["nodes"]) {
        if (!ni.is_number_integer()) {
          if (error) *error = "glb: non-integer scene root node index";
          return false;
        }
        if (!visit_node(visit_node, ni.get<int>(), Mat4Identity(), 0)) {
          return false;
        }
      }
      traversed_scene = true;
    }
  }
  if (!traversed_scene) {
    for (size_t mi = 0; mi < doc["meshes"].size(); ++mi) {
      node_refs.push_back(NodeMeshRef{static_cast<int>(mi), Mat4Identity()});
    }
  }
  if (node_refs.empty()) {
    if (error) *error = "glb: document contains no valid triangle geometry";
    return false;
  }

  // 2. Summarize each referenced unique mesh (local bounds & vertex/index counts).
  struct MeshSummary {
    bool scanned{false};
    bool has_bounds{false};
    Vec3d local_min{0.0, 0.0, 0.0};
    Vec3d local_max{0.0, 0.0, 0.0};
    double local_diag_m{0.0};
    size_t vertex_count{0};
    size_t index_count{0};
  };
  std::vector<MeshSummary> mesh_summaries(doc["meshes"].size());

  for (const auto& ref : node_refs) {
    MeshSummary& ms = mesh_summaries[static_cast<size_t>(ref.mesh_idx)];
    if (ms.scanned) continue;
    ms.scanned = true;
    const auto& mj = doc["meshes"][static_cast<size_t>(ref.mesh_idx)];
    if (!mj.is_object() || !mj.contains("primitives") ||
        !mj["primitives"].is_array()) {
      if (error) *error = "glb: malformed mesh entry";
      return false;
    }
    for (const auto& prim : mj["primitives"]) {
      if (!prim.is_object()) continue;
      const int mode = prim.value("mode", kGltfPrimitiveModeTriangles);
      if (mode != kGltfPrimitiveModeTriangles) continue;
      if (!prim.contains("attributes") || !prim["attributes"].is_object() ||
          !prim["attributes"].contains("POSITION") ||
          !prim["attributes"]["POSITION"].is_number_integer()) {
        if (error) *error = "glb: primitive missing POSITION attribute";
        return false;
      }
      const int pos_idx = prim["attributes"]["POSITION"].get<int>();
      ResolvedAccessor pos_acc;
      if (!ResolveAccessor(doc, buffers, pos_idx, &pos_acc, error)) {
        return false;
      }
      if (pos_acc.component_type != kGltfComponentFloat ||
          pos_acc.num_components != 3u) {
        if (error) *error = "glb: POSITION accessor must be VEC3 FLOAT";
        return false;
      }
      size_t p_indices = pos_acc.count;
      if (prim.contains("indices") && prim["indices"].is_number_integer()) {
        ResolvedAccessor idx_acc;
        if (!ResolveAccessor(doc, buffers, prim["indices"].get<int>(), &idx_acc,
                             error)) {
          return false;
        }
        p_indices = idx_acc.count;
      }
      const size_t tri_idx = (p_indices / 3u) * 3u;
      if (tri_idx == 0u) continue;
      const bool has_norm = prim["attributes"].contains("NORMAL") &&
                            prim["attributes"]["NORMAL"].is_number_integer();
      ms.vertex_count += has_norm ? pos_acc.count : tri_idx;
      ms.index_count += tri_idx;

      const auto& pos_json = doc["accessors"][static_cast<size_t>(pos_idx)];
      bool used_json_minmax = false;
      if (pos_json.contains("min") && pos_json["min"].is_array() &&
          pos_json["min"].size() == 3u && pos_json.contains("max") &&
          pos_json["max"].is_array() && pos_json["max"].size() == 3u) {
        Vec3d pmin{}, pmax{};
        bool ok = true;
        for (size_t k = 0; k < 3u; ++k) {
          if (!pos_json["min"][k].is_number() ||
              !pos_json["max"][k].is_number()) {
            ok = false;
            break;
          }
          pmin[k] = pos_json["min"][k].get<double>();
          pmax[k] = pos_json["max"][k].get<double>();
          if (!std::isfinite(pmin[k]) || !std::isfinite(pmax[k])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          if (!ms.has_bounds) {
            ms.local_min = pmin;
            ms.local_max = pmax;
            ms.has_bounds = true;
          } else {
            for (size_t k = 0; k < 3u; ++k) {
              ms.local_min[k] = std::min(ms.local_min[k], pmin[k]);
              ms.local_max[k] = std::max(ms.local_max[k], pmax[k]);
            }
          }
          used_json_minmax = true;
        }
      }
      if (!used_json_minmax) {
        for (size_t vi = 0; vi < pos_acc.count; ++vi) {
          const uint8_t* pp = pos_acc.data + vi * pos_acc.stride;
          const Vec3d p{static_cast<double>(ReadLeF32(pp)),
                        static_cast<double>(ReadLeF32(pp + 4u)),
                        static_cast<double>(ReadLeF32(pp + 8u))};
          if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
              !std::isfinite(p[2])) {
            if (error) *error = "glb: non-finite vertex position";
            return false;
          }
          if (!ms.has_bounds) {
            ms.local_min = p;
            ms.local_max = p;
            ms.has_bounds = true;
          } else {
            for (size_t k = 0; k < 3u; ++k) {
              ms.local_min[k] = std::min(ms.local_min[k], p[k]);
              ms.local_max[k] = std::max(ms.local_max[k], p[k]);
            }
          }
        }
      }
    }
    if (ms.has_bounds) {
      const double dx = ms.local_max[0] - ms.local_min[0];
      const double dy = ms.local_max[1] - ms.local_min[1];
      const double dz = ms.local_max[2] - ms.local_min[2];
      ms.local_diag_m = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
  }

  // 3. Compute raw world bounds and instanced geometry totals across all nodes.
  uint64_t total_instanced_verts = 0;
  uint64_t total_instanced_indices = 0;
  Vec3d raw_min{0.0, 0.0, 0.0};
  Vec3d raw_max{0.0, 0.0, 0.0};
  bool has_raw_bounds = false;
  for (const auto& ref : node_refs) {
    const MeshSummary& ms = mesh_summaries[static_cast<size_t>(ref.mesh_idx)];
    if (ms.index_count == 0u) continue;
    total_instanced_verts += ms.vertex_count;
    total_instanced_indices += ms.index_count;
    if (ms.has_bounds) {
      ExpandBoundsWithBox(ref.world_m, ms.local_min, ms.local_max, raw_min,
                          raw_max, has_raw_bounds);
    }
  }
  if (total_instanced_indices == 0u || !has_raw_bounds) {
    if (error) *error = "glb: document contains no valid triangle geometry";
    return false;
  }

  // 4. Determine coordinate conversion & FieldLayout alignment matrix M_post.
  if (!preserve_z_up) {
    const double raw_dx = raw_max[0] - raw_min[0];
    const double raw_dy = raw_max[1] - raw_min[1];
    const double raw_dz = raw_max[2] - raw_min[2];
    if (raw_dx >= kAutoZUpMinHorizontalExtentM &&
        raw_dy >= kAutoZUpMinHorizontalExtentM &&
        raw_dz >= kAutoZUpMinVerticalExtentM &&
        raw_dz <= kAutoZUpMaxVerticalExtentM &&
        raw_dz < kAutoZUpHeightRatio * std::min(raw_dx, raw_dy) &&
        raw_min[2] >= -kAutoZUpFloorTolM) {
      preserve_z_up = true;
    }
  }

  Mat4 post_m = preserve_z_up ? Mat4Identity() : Mat4YUpToNwuZUp();

  auto compute_post_bounds = [&](const Mat4& pm, Vec3d& out_min,
                                 Vec3d& out_max) {
    bool has_b = false;
    for (const auto& ref : node_refs) {
      const MeshSummary& ms = mesh_summaries[static_cast<size_t>(ref.mesh_idx)];
      if (!ms.has_bounds || ms.index_count == 0u) continue;
      ExpandBoundsWithBox(Mat4Mul(pm, ref.world_m), ms.local_min, ms.local_max,
                          out_min, out_max, has_b);
    }
  };

  if (options.align_to_field_bounds && options.align_layout != nullptr &&
      options.align_layout->length_m > 0.0 &&
      options.align_layout->width_m > 0.0) {
    Vec3d bmin{}, bmax{};
    compute_post_bounds(post_m, bmin, bmax);
    const double extent_x = bmax[0] - bmin[0];
    const double extent_y = bmax[1] - bmin[1];
    if (!preserve_z_up && extent_x >= kMinFieldFootprintExtentM &&
        extent_y >= kMinFieldFootprintExtentM &&
        options.align_layout->length_m >
            options.align_layout->width_m * kFieldAspectAlignRatio &&
        extent_y > extent_x * kFieldAspectAlignRatio) {
      post_m = Mat4Mul(Mat4RotateMinus90Z(), post_m);
      compute_post_bounds(post_m, bmin, bmax);
    }

    const double field_l = options.align_layout->length_m;
    const double field_w = options.align_layout->width_m;
    const double target_cx =
        0.5 * (options.align_layout->min_x_m() + options.align_layout->max_x_m());
    const double target_cy =
        0.5 * (options.align_layout->min_y_m() + options.align_layout->max_y_m());
    const bool already_origin_centered =
        (bmin[0] < -kOriginCenteredFieldFraction * field_l &&
         bmax[0] > kOriginCenteredFieldFraction * field_l &&
         bmin[1] < -kOriginCenteredFieldFraction * field_w &&
         bmax[1] > kOriginCenteredFieldFraction * field_w &&
         bmin[2] >= -kOriginCenteredFloorTolM &&
         bmin[2] <= kOriginCenteredFloorTolM);
    double dx = 0.0;
    double dy = 0.0;
    double dz = 0.0;
    if (already_origin_centered) {
      // Preserve CAD (0, 0, 0) field center even with asymmetric sideline props.
      dx = target_cx;
      dy = target_cy;
      dz = 0.0;
    } else {
      dx = target_cx - 0.5 * (bmin[0] + bmax[0]);
      dy = target_cy - 0.5 * (bmin[1] + bmax[1]);
      dz = -bmin[2];
    }
    post_m = Mat4Mul(Mat4Translate(dx, dy, dz), post_m);
  }

  // 5. Shared primitive parser: writes geometry into `verts_out` and
  //    appends triangle indices into `indices_by_mat_out`.
  size_t total_unique_indices = 0;
  auto append_mesh_geometry =
      [&](int mesh_idx, const Mat4& xform_m,
          std::vector<FieldVertex3D>& verts_out,
          std::unordered_map<uint32_t, std::vector<uint32_t>>& indices_by_mat_out)
      -> bool {
    const auto& mj = doc["meshes"][static_cast<size_t>(mesh_idx)];
    const double det = Mat4Upper3x3Det(xform_m);
    const bool flip_winding = (det < -kDetEps);

    for (const auto& prim : mj["primitives"]) {
      if (!prim.is_object()) continue;
      const int mode = prim.value("mode", kGltfPrimitiveModeTriangles);
      if (mode != kGltfPrimitiveModeTriangles) continue;
      if (!prim.contains("attributes") || !prim["attributes"].is_object() ||
          !prim["attributes"].contains("POSITION") ||
          !prim["attributes"]["POSITION"].is_number_integer()) {
        if (error) *error = "glb: primitive missing POSITION attribute";
        return false;
      }

      uint32_t mat_idx = default_material_idx;
      if (prim.contains("material") && prim["material"].is_number_integer()) {
        const int mi = prim["material"].get<int>();
        if (mi < 0 || static_cast<size_t>(mi) >= default_material_idx) {
          if (error) *error = "glb: primitive material index out of range";
          return false;
        }
        mat_idx = static_cast<uint32_t>(mi);
      }
      if (result.materials[mat_idx].alpha_blend &&
          result.materials[mat_idx].base_color[3] < kMinVisibleAlpha) {
        continue;
      }

      const auto& attrs = prim["attributes"];
      ResolvedAccessor pos_acc;
      if (!ResolveAccessor(doc, buffers, attrs["POSITION"].get<int>(), &pos_acc,
                           error)) {
        return false;
      }
      if (pos_acc.component_type != kGltfComponentFloat ||
          pos_acc.num_components != 3u) {
        if (error) *error = "glb: POSITION accessor must be VEC3 FLOAT";
        return false;
      }

      ResolvedAccessor norm_acc;
      bool has_norm = false;
      if (attrs.contains("NORMAL") && attrs["NORMAL"].is_number_integer()) {
        if (!ResolveAccessor(doc, buffers, attrs["NORMAL"].get<int>(), &norm_acc,
                             error)) {
          return false;
        }
        if (norm_acc.component_type != kGltfComponentFloat ||
            norm_acc.num_components != 3u || norm_acc.count != pos_acc.count) {
          if (error) *error = "glb: invalid NORMAL accessor";
          return false;
        }
        has_norm = true;
      }

      ResolvedAccessor uv_acc;
      bool has_uv = false;
      if (attrs.contains("TEXCOORD_0") &&
          attrs["TEXCOORD_0"].is_number_integer()) {
        if (!ResolveAccessor(doc, buffers, attrs["TEXCOORD_0"].get<int>(),
                             &uv_acc, error)) {
          return false;
        }
        if (uv_acc.num_components == 2u && uv_acc.count == pos_acc.count) {
          has_uv = true;
        }
      }

      ResolvedAccessor color_acc;
      bool has_color = false;
      if (attrs.contains("COLOR_0") && attrs["COLOR_0"].is_number_integer()) {
        if (!ResolveAccessor(doc, buffers, attrs["COLOR_0"].get<int>(),
                             &color_acc, error)) {
          return false;
        }
        if ((color_acc.num_components == 3u || color_acc.num_components == 4u) &&
            color_acc.count == pos_acc.count) {
          has_color = true;
        }
      }

      std::vector<uint32_t> prim_indices;
      if (prim.contains("indices") && prim["indices"].is_number_integer()) {
        ResolvedAccessor idx_acc;
        if (!ResolveAccessor(doc, buffers, prim["indices"].get<int>(), &idx_acc,
                             error)) {
          return false;
        }
        if (idx_acc.num_components != 1u) {
          if (error) *error = "glb: indices accessor must be SCALAR";
          return false;
        }
        prim_indices.resize(idx_acc.count);
        for (size_t i = 0; i < idx_acc.count; ++i) {
          uint32_t idx_val = 0;
          if (!ReadIndexValue(idx_acc, i, &idx_val)) {
            if (error) *error = "glb: unsupported index componentType";
            return false;
          }
          if (idx_val >= pos_acc.count) {
            if (error) *error = "glb: triangle index out of vertex bounds";
            return false;
          }
          prim_indices[i] = idx_val;
        }
      } else {
        prim_indices.resize(pos_acc.count);
        for (size_t i = 0; i < pos_acc.count; ++i) {
          prim_indices[i] = static_cast<uint32_t>(i);
        }
      }

      const size_t tri_indices = (prim_indices.size() / 3u) * 3u;
      if (tri_indices == 0u) continue;
      if (total_unique_indices + tri_indices > kMaxGlbIndices) {
        if (error) *error = "glb: mesh exceeds maximum index count";
        return false;
      }

      auto read_vertex = [&](uint32_t vi, FieldVertex3D* vout) -> bool {
        const uint8_t* pp = pos_acc.data + static_cast<size_t>(vi) * pos_acc.stride;
        const Vec3d raw_p{static_cast<double>(ReadLeF32(pp)),
                          static_cast<double>(ReadLeF32(pp + 4u)),
                          static_cast<double>(ReadLeF32(pp + 8u))};
        if (!std::isfinite(raw_p[0]) || !std::isfinite(raw_p[1]) ||
            !std::isfinite(raw_p[2])) {
          if (error) *error = "glb: non-finite vertex position";
          return false;
        }
        const Vec3d wp = Mat4TransformPoint(xform_m, raw_p);
        vout->position_m = {static_cast<float>(wp[0]), static_cast<float>(wp[1]),
                            static_cast<float>(wp[2])};

        if (has_norm) {
          const uint8_t* np =
              norm_acc.data + static_cast<size_t>(vi) * norm_acc.stride;
          const Vec3d raw_n{static_cast<double>(ReadLeF32(np)),
                            static_cast<double>(ReadLeF32(np + 4u)),
                            static_cast<double>(ReadLeF32(np + 8u))};
          if (!std::isfinite(raw_n[0]) || !std::isfinite(raw_n[1]) ||
              !std::isfinite(raw_n[2])) {
            if (error) *error = "glb: non-finite vertex normal";
            return false;
          }
          const Vec3d wn = Mat4TransformNormal(xform_m, raw_n);
          vout->normal = {static_cast<float>(wn[0]), static_cast<float>(wn[1]),
                          static_cast<float>(wn[2])};
        } else {
          vout->normal = {0.0f, 0.0f, 1.0f};
        }

        if (has_uv) {
          const size_t cb = ComponentByteSize(uv_acc.component_type);
          const uint8_t* up =
              uv_acc.data + static_cast<size_t>(vi) * uv_acc.stride;
          const float u = ReadComponentAsFloat(up, uv_acc.component_type,
                                               uv_acc.normalized);
          const float v = ReadComponentAsFloat(up + cb, uv_acc.component_type,
                                               uv_acc.normalized);
          vout->uv = {std::isfinite(u) ? u : 0.0f, std::isfinite(v) ? v : 0.0f};
        } else {
          vout->uv = {0.0f, 0.0f};
        }

        if (has_color) {
          const size_t cb = ComponentByteSize(color_acc.component_type);
          const uint8_t* cp =
              color_acc.data + static_cast<size_t>(vi) * color_acc.stride;
          for (size_t c = 0; c < color_acc.num_components; ++c) {
            const float cv = ReadComponentAsFloat(
                cp + c * cb, color_acc.component_type, color_acc.normalized);
            vout->color[c] =
                std::isfinite(cv) ? std::clamp(cv, 0.0f, 1.0f) : 1.0f;
          }
          if (color_acc.num_components == 3u) vout->color[3] = 1.0f;
        } else {
          vout->color = {1.0f, 1.0f, 1.0f, 1.0f};
        }
        return true;
      };

      auto& mat_indices = indices_by_mat_out[mat_idx];
      if (has_norm) {
        if (verts_out.size() + pos_acc.count > kMaxGlbVertices) {
          if (error) *error = "glb: mesh exceeds maximum vertex count";
          return false;
        }
        const uint32_t base_v = static_cast<uint32_t>(verts_out.size());
        verts_out.resize(base_v + pos_acc.count);
        for (size_t vi = 0; vi < pos_acc.count; ++vi) {
          if (!read_vertex(static_cast<uint32_t>(vi),
                           &verts_out[base_v + vi])) {
            return false;
          }
        }
        mat_indices.reserve(mat_indices.size() + tri_indices);
        for (size_t t = 0; t < tri_indices; t += 3u) {
          mat_indices.push_back(base_v + prim_indices[t]);
          if (flip_winding) {
            mat_indices.push_back(base_v + prim_indices[t + 2u]);
            mat_indices.push_back(base_v + prim_indices[t + 1u]);
          } else {
            mat_indices.push_back(base_v + prim_indices[t + 1u]);
            mat_indices.push_back(base_v + prim_indices[t + 2u]);
          }
        }
      } else {
        if (verts_out.size() + tri_indices > kMaxGlbVertices) {
          if (error) *error = "glb: mesh exceeds maximum vertex count";
          return false;
        }
        mat_indices.reserve(mat_indices.size() + tri_indices);
        for (size_t t = 0; t < tri_indices; t += 3u) {
          FieldVertex3D v0, v1, v2;
          const uint32_t i0 = prim_indices[t];
          const uint32_t i1 = flip_winding ? prim_indices[t + 2u]
                                           : prim_indices[t + 1u];
          const uint32_t i2 = flip_winding ? prim_indices[t + 1u]
                                           : prim_indices[t + 2u];
          if (!read_vertex(i0, &v0) || !read_vertex(i1, &v1) ||
              !read_vertex(i2, &v2)) {
            return false;
          }
          const Vec3d e1{
              static_cast<double>(v1.position_m[0]) - v0.position_m[0],
              static_cast<double>(v1.position_m[1]) - v0.position_m[1],
              static_cast<double>(v1.position_m[2]) - v0.position_m[2],
          };
          const Vec3d e2{
              static_cast<double>(v2.position_m[0]) - v0.position_m[0],
              static_cast<double>(v2.position_m[1]) - v0.position_m[1],
              static_cast<double>(v2.position_m[2]) - v0.position_m[2],
          };
          const Vec3d fn = Vec3Normalize(Vec3Cross(e1, e2));
          const std::array<float, 3> fnf = {static_cast<float>(fn[0]),
                                            static_cast<float>(fn[1]),
                                            static_cast<float>(fn[2])};
          v0.normal = fnf;
          v1.normal = fnf;
          v2.normal = fnf;
          const uint32_t base_v = static_cast<uint32_t>(verts_out.size());
          verts_out.push_back(v0);
          verts_out.push_back(v1);
          verts_out.push_back(v2);
          mat_indices.push_back(base_v + 0u);
          mat_indices.push_back(base_v + 1u);
          mat_indices.push_back(base_v + 2u);
        }
      }
      total_unique_indices += tri_indices;
    }
    return true;
  };

  // 6. Emit either baked world-space geometry (single-node small scenes) or
  //    GPU-instanced batches with exact per-instance bounding spheres (all
  //    multi-instance scenes and massive Onshape FRC CAD assemblies).
  const bool bake_flat = (node_refs.size() <= 1u &&
                          total_instanced_verts <= kBakeFlattenMaxVertices &&
                          total_instanced_indices <= kBakeFlattenMaxIndices);
  if (bake_flat) {
    std::unordered_map<uint32_t, std::vector<uint32_t>> indices_by_mat;
    for (const auto& ref : node_refs) {
      if (!append_mesh_geometry(ref.mesh_idx, Mat4Mul(post_m, ref.world_m),
                                result.vertices, indices_by_mat)) {
        return false;
      }
    }
    if (total_unique_indices == 0u || result.vertices.empty()) {
      if (error) *error = "glb: document contains no valid triangle geometry";
      return false;
    }
    result.instances = {FieldInstance3D{}};
    result.indices.reserve(total_unique_indices);
    for (int pass = 0; pass < 2; ++pass) {
      const bool want_blend = (pass == 1);
      for (uint32_t m = 0; m < result.materials.size(); ++m) {
        if (result.materials[m].alpha_blend != want_blend) continue;
        const auto it = indices_by_mat.find(m);
        if (it == indices_by_mat.end() || it->second.empty()) continue;
        const uint32_t first = static_cast<uint32_t>(result.indices.size());
        result.indices.insert(result.indices.end(), it->second.begin(),
                              it->second.end());
        result.submeshes.push_back(FieldSubmesh3D{
            .first_index = first,
            .index_count = static_cast<uint32_t>(it->second.size()),
            .material_index = m,
            .first_instance = 0u,
            .instance_count = 1u,
        });
      }
    }
    result.total_instanced_triangles = result.indices.size() / 3u;
    RecomputeMeshBounds(result);
  } else {
    const bool massive_cad =
        (total_instanced_indices / 3u > kMassiveCadLodThresholdTris);
    std::unordered_map<int, std::vector<Mat4>> instances_by_mesh;
    std::vector<double> max_world_diag_m(doc["meshes"].size(), 0.0);
    for (const auto& ref : node_refs) {
      const MeshSummary& ms = mesh_summaries[static_cast<size_t>(ref.mesh_idx)];
      if (ms.index_count == 0u) continue;
      const Mat4 world_m = Mat4Mul(post_m, ref.world_m);
      const double sx = std::sqrt(world_m[0] * world_m[0] +
                                  world_m[1] * world_m[1] +
                                  world_m[2] * world_m[2]);
      const double sy = std::sqrt(world_m[4] * world_m[4] +
                                  world_m[5] * world_m[5] +
                                  world_m[6] * world_m[6]);
      const double sz = std::sqrt(world_m[8] * world_m[8] +
                                  world_m[9] * world_m[9] +
                                  world_m[10] * world_m[10]);
      const double world_diag_m = ms.local_diag_m * std::max({sx, sy, sz});
      if (massive_cad && world_diag_m < kMassiveCadMinPartDiagM) continue;
      instances_by_mesh[ref.mesh_idx].push_back(world_m);
      max_world_diag_m[static_cast<size_t>(ref.mesh_idx)] =
          std::max(max_world_diag_m[static_cast<size_t>(ref.mesh_idx)],
                   world_diag_m);
    }

    // Allocate physical size-aware per-unique-mesh triangle targets when the
    // kept instanced CAD scene exceeds `kMassiveCadTargetTris`.
    uint64_t kept_pre_lod_tris = 0;
    for (const auto& [mi, mats] : instances_by_mesh) {
      const size_t unique_tris =
          mesh_summaries[static_cast<size_t>(mi)].index_count / 3u;
      kept_pre_lod_tris += static_cast<uint64_t>(unique_tris) * mats.size();
    }

    std::vector<size_t> lod_target_tris(doc["meshes"].size(), 0u);
    if (options.enable_massive_cad_lod &&
        kept_pre_lod_tris > kMassiveCadTargetTris) {
      struct LodCandidate {
        size_t mesh_idx{0};
        size_t unique_tris{0};
        size_t inst_count{0};
        double inst_weight{0.0};
        double raw_target_unique{0.0};
        bool fixed{false};
      };
      std::vector<LodCandidate> candidates;
      uint64_t protected_tris = 0;

      for (const auto& [mi_int, mats] : instances_by_mesh) {
        const size_t mi = static_cast<size_t>(mi_int);
        const size_t unique_tris = mesh_summaries[mi].index_count / 3u;
        const size_t inst_cnt = mats.size();
        const uint64_t inst_tris = static_cast<uint64_t>(unique_tris) * inst_cnt;
        if (unique_tris <= kLodMinUniqueTris ||
            inst_tris <= kLodMinInstancedTris) {
          protected_tris += inst_tris;
          continue;
        }
        const double diag =
            std::max(max_world_diag_m[mi], kLodMinImportanceDiagM);
        const double importance = std::pow(diag, kLodImportanceDiagExponent);
        // Lagrange-optimal allocation: unique tris ~ importance / sqrt(I), so
        // instanced tris ~ importance * sqrt(I).
        const double inst_weight =
            importance * std::sqrt(static_cast<double>(inst_cnt));
        candidates.push_back(LodCandidate{
            .mesh_idx = mi,
            .unique_tris = unique_tris,
            .inst_count = inst_cnt,
            .inst_weight = inst_weight,
        });
      }

      double remaining_budget =
          (kMassiveCadTargetTris > protected_tris)
              ? static_cast<double>(kMassiveCadTargetTris - protected_tris)
              : (0.5 * static_cast<double>(kMassiveCadTargetTris));

      // Water-fill budget across candidates so meshes whose target exceeds
      // their actual triangle count return unused budget to heavy meshes.
      for (int pass = 0; pass < kLodBudgetWaterfillPasses; ++pass) {
        double weight_sum = 0.0;
        for (const auto& c : candidates) {
          if (!c.fixed) weight_sum += c.inst_weight;
        }
        if (!(weight_sum > 0.0) || !(remaining_budget > 0.0)) break;

        bool newly_fixed = false;
        for (auto& c : candidates) {
          if (c.fixed) continue;
          const double alloc_inst =
              remaining_budget * (c.inst_weight / weight_sum);
          const double alloc_unique =
              alloc_inst / static_cast<double>(c.inst_count);
          if (alloc_unique >= static_cast<double>(c.unique_tris)) {
            c.raw_target_unique = static_cast<double>(c.unique_tris);
            c.fixed = true;
            remaining_budget =
                std::max(0.0, remaining_budget -
                                  static_cast<double>(c.unique_tris) *
                                      static_cast<double>(c.inst_count));
            newly_fixed = true;
          } else {
            c.raw_target_unique = alloc_unique;
          }
        }
        if (!newly_fixed) break;
      }

      for (const auto& c : candidates) {
        const size_t clamped_target = std::clamp<size_t>(
            static_cast<size_t>(std::lround(c.raw_target_unique)),
            kLodMinTargetTrisPerMesh, c.unique_tris);
        if (clamped_target < c.unique_tris) {
          lod_target_tris[c.mesh_idx] = clamped_target;
        }
      }
    }

    struct PendingInstancedBatch {
      uint32_t first_index{0};
      uint32_t index_count{0};
      uint32_t material_index{0};
      uint32_t first_instance{0};
      uint32_t instance_count{0};
    };
    std::vector<PendingInstancedBatch> pending_batches;
    Vec3d inst_bmin{0.0, 0.0, 0.0};
    Vec3d inst_bmax{0.0, 0.0, 0.0};
    bool has_inst_bounds = false;
    uint64_t kept_inst_tris = 0;

    for (size_t mi = 0; mi < doc["meshes"].size(); ++mi) {
      const auto it_inst = instances_by_mesh.find(static_cast<int>(mi));
      if (it_inst == instances_by_mesh.end() || it_inst->second.empty()) {
        continue;
      }
      const MeshSummary& ms = mesh_summaries[mi];
      std::unordered_map<uint32_t, std::vector<uint32_t>> local_by_mat;
      const size_t mesh_lod_target = lod_target_tris[mi];

      if (mesh_lod_target > 0u) {
        // Decode this unique mesh locally, run watertight vertex-clustering LOD,
        // and append only the compacted decimated vertices to `result.vertices`.
        std::vector<FieldVertex3D> local_verts;
        if (!append_mesh_geometry(static_cast<int>(mi), Mat4Identity(),
                                  local_verts, local_by_mat)) {
          return false;
        }
        if (local_by_mat.empty() || local_verts.empty()) continue;

        size_t total_mesh_tris = 0;
        for (const auto& [mat_idx, idx_vec] : local_by_mat) {
          total_mesh_tris += idx_vec.size() / 3u;
        }
        const Vec3d* origin_ptr = ms.has_bounds ? &ms.local_min : nullptr;
        const bool single_material = (local_by_mat.size() == 1u);

        for (auto& [mat_idx, idx_vec] : local_by_mat) {
          if (idx_vec.size() < 3u) continue;
          const size_t mat_tris = idx_vec.size() / 3u;
          const size_t mat_target =
              single_material
                  ? mesh_lod_target
                  : std::max<size_t>(
                        kLodMinSurvivingTris,
                        static_cast<size_t>(std::lround(
                            static_cast<double>(mesh_lod_target) *
                            static_cast<double>(mat_tris) /
                            static_cast<double>(
                                std::max<size_t>(1u, total_mesh_tris)))));
          std::vector<FieldVertex3D> mat_verts =
              single_material ? std::move(local_verts) : local_verts;
          if (mat_tris > mat_target) {
            VertexClusteringOptions vc_opts;
            vc_opts.target_triangles = mat_target;
            std::string lod_err;
            (void)DecimateMeshVertexClusteringInternal(
                mat_verts, idx_vec, vc_opts, origin_ptr, &lod_err);
          }
          if (result.vertices.size() + mat_verts.size() > kMaxGlbVertices) {
            if (error) *error = "glb: mesh exceeds maximum vertex count";
            return false;
          }
          const uint32_t base_v = static_cast<uint32_t>(result.vertices.size());
          result.vertices.insert(result.vertices.end(), mat_verts.begin(),
                                 mat_verts.end());
          for (uint32_t& idx : idx_vec) idx += base_v;
        }
      } else {
        if (!append_mesh_geometry(static_cast<int>(mi), Mat4Identity(),
                                  result.vertices, local_by_mat)) {
          return false;
        }
        if (local_by_mat.empty()) continue;
      }

      const uint32_t first_inst = static_cast<uint32_t>(result.instances.size());
      const uint32_t inst_cnt = static_cast<uint32_t>(it_inst->second.size());
      result.instances.reserve(result.instances.size() + inst_cnt);
      const Vec3d* bmin_ptr = ms.has_bounds ? &ms.local_min : nullptr;
      const Vec3d* bmax_ptr = ms.has_bounds ? &ms.local_max : nullptr;
      for (const Mat4& wm : it_inst->second) {
        result.instances.push_back(MakeFieldInstance(wm, bmin_ptr, bmax_ptr));
        if (ms.has_bounds) {
          ExpandBoundsWithBox(wm, ms.local_min, ms.local_max, inst_bmin,
                              inst_bmax, has_inst_bounds);
        }
      }
      for (const auto& [mat_idx, idx_vec] : local_by_mat) {
        if (idx_vec.empty()) continue;
        const uint32_t first_idx = static_cast<uint32_t>(result.indices.size());
        result.indices.insert(result.indices.end(), idx_vec.begin(),
                              idx_vec.end());
        pending_batches.push_back(PendingInstancedBatch{
            .first_index = first_idx,
            .index_count = static_cast<uint32_t>(idx_vec.size()),
            .material_index = mat_idx,
            .first_instance = first_inst,
            .instance_count = inst_cnt,
        });
        kept_inst_tris +=
            static_cast<uint64_t>(idx_vec.size() / 3u) * inst_cnt;
      }
    }

    if (pending_batches.empty() || result.vertices.empty()) {
      if (error) *error = "glb: document contains no valid triangle geometry";
      return false;
    }

    // Order opaque submeshes before alpha_blend submeshes (grouped by material).
    result.submeshes.reserve(pending_batches.size());
    for (int pass = 0; pass < 2; ++pass) {
      const bool want_blend = (pass == 1);
      for (const auto& b : pending_batches) {
        if (result.materials[b.material_index].alpha_blend != want_blend) {
          continue;
        }
        result.submeshes.push_back(FieldSubmesh3D{
            .first_index = b.first_index,
            .index_count = b.index_count,
            .material_index = b.material_index,
            .first_instance = b.first_instance,
            .instance_count = b.instance_count,
        });
      }
    }
    result.total_instanced_triangles = kept_inst_tris;
    if (has_inst_bounds) {
      result.bounds_min_m = {static_cast<float>(inst_bmin[0]),
                             static_cast<float>(inst_bmin[1]),
                             static_cast<float>(inst_bmin[2])};
      result.bounds_max_m = {static_cast<float>(inst_bmax[0]),
                             static_cast<float>(inst_bmax[1]),
                             static_cast<float>(inst_bmax[2])};
    } else {
      RecomputeMeshBounds(result);
    }
  }
  result.is_procedural = false;

  *out = std::move(result);
  return true;
}

bool LoadGlbFromFile(const std::filesystem::path& path,
                     const GlbLoadOptions& options, FieldSceneMesh* out,
                     std::string* error) {
  std::error_code ec;
  const auto status = std::filesystem::symlink_status(path, ec);
  if (ec || !std::filesystem::exists(status) ||
      !std::filesystem::is_regular_file(status)) {
    if (error) *error = "glb: file does not exist or is not a regular file";
    return false;
  }
  const uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec || size < kGlbHeaderBytes || size > kMaxGlbFileBytes) {
    if (error) *error = "glb: file size invalid or exceeds 128 MiB cap";
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (error) *error = "glb: failed to open file";
    return false;
  }
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size));
  if (!in || static_cast<size_t>(in.gcount()) != buf.size()) {
    if (error) *error = "glb: failed to read file contents";
    return false;
  }
  return LoadGlbFromBytes(buf, options, out, error);
}

FieldSceneMesh BuildProceduralFieldSceneMesh(const FieldLayout& layout) {
  ProceduralMeshBuilder b;

  const double min_x = layout.min_x_m();
  const double max_x = layout.max_x_m();
  const double min_y = layout.min_y_m();
  const double max_y = layout.max_y_m();
  const double field_l =
      (max_x > min_x) ? (max_x - min_x) : kDefaultFieldLengthM;
  const double field_w =
      (max_y > min_y) ? (max_y - min_y) : kDefaultFieldWidthM;
  const double x0 = (max_x > min_x) ? min_x : (-0.5 * field_l);
  const double x1 = x0 + field_l;
  const double y0 = (max_y > min_y) ? min_y : (-0.5 * field_w);
  const double y1 = y0 + field_w;
  const double cx = 0.5 * (x0 + x1);
  const double cy = 0.5 * (y0 + y1);

  // WPILib 2027 field_center places Blue wall on +X; legacy blue_wall places Blue on min_x.
  const bool blue_on_pos_x =
      (layout.origin_convention == FieldOriginConvention::kFieldCenter2027);

  // Materials palette (linear PBR reflectance tuned for realistic FRC arena).
  const uint32_t mat_carpet = b.AddMaterial(FieldMaterial3D{
      .name = "frc_carpet",
      .base_color = {0.22f, 0.24f, 0.27f, 1.0f},
      .metallic = 0.0f,
      .roughness = 0.92f,
      .procedural_kind = kFieldProceduralSurfaceCarpet,
  });
  const uint32_t mat_concrete = b.AddMaterial(FieldMaterial3D{
      .name = "venue_concrete",
      .base_color = {0.14f, 0.15f, 0.17f, 1.0f},
      .metallic = 0.0f,
      .roughness = 0.88f,
      .procedural_kind = kFieldProceduralSurfaceConcrete,
  });
  const uint32_t mat_blue_wall = b.AddMaterial(FieldMaterial3D{
      .name = "blue_alliance",
      .base_color = {0.11f, 0.27f, 0.62f, 1.0f},
      .metallic = 0.18f,
      .roughness = 0.48f,
      .procedural_kind = kFieldProceduralSurfaceMetalPanel,
  });
  const uint32_t mat_red_wall = b.AddMaterial(FieldMaterial3D{
      .name = "red_alliance",
      .base_color = {0.64f, 0.14f, 0.15f, 1.0f},
      .metallic = 0.18f,
      .roughness = 0.48f,
      .procedural_kind = kFieldProceduralSurfaceMetalPanel,
  });
  const uint32_t mat_aluminum = b.AddMaterial(FieldMaterial3D{
      .name = "anodized_aluminum",
      .base_color = {0.62f, 0.65f, 0.70f, 1.0f},
      .metallic = 0.78f,
      .roughness = 0.34f,
      .procedural_kind = kFieldProceduralSurfaceMetalPanel,
  });
  const uint32_t mat_dark_steel = b.AddMaterial(FieldMaterial3D{
      .name = "dark_steel",
      .base_color = {0.13f, 0.14f, 0.16f, 1.0f},
      .metallic = 0.55f,
      .roughness = 0.45f,
  });
  const uint32_t mat_hub_body = b.AddMaterial(FieldMaterial3D{
      .name = "hub_composite",
      .base_color = {0.26f, 0.29f, 0.34f, 1.0f},
      .metallic = 0.35f,
      .roughness = 0.42f,
      .procedural_kind = kFieldProceduralSurfaceMetalPanel,
  });
  const uint32_t mat_polycarb = b.AddMaterial(FieldMaterial3D{
      .name = "polycarbonate_glass",
      .base_color = {0.68f, 0.80f, 0.90f, 0.24f},
      .metallic = 0.05f,
      .roughness = 0.12f,
      .alpha_blend = true,
      .double_sided = true,
  });
  const uint32_t mat_game_piece = b.AddMaterial(FieldMaterial3D{
      .name = "frc_game_piece_gold",
      .base_color = {0.88f, 0.62f, 0.08f, 1.0f},
      .metallic = 0.05f,
      .roughness = 0.44f,
  });
  const uint32_t mat_arena_wall = b.AddMaterial(FieldMaterial3D{
      .name = "arena_backdrop",
      .base_color = {0.09f, 0.11f, 0.15f, 1.0f},
      .metallic = 0.05f,
      .roughness = 0.90f,
  });
  const uint32_t mat_arena_banner = b.AddMaterial(FieldMaterial3D{
      .name = "arena_banner",
      .base_color = {0.16f, 0.21f, 0.30f, 1.0f},
      .metallic = 0.08f,
      .roughness = 0.72f,
  });
  const uint32_t mat_light_panel = b.AddMaterial(FieldMaterial3D{
      .name = "stadium_light",
      .base_color = {0.95f, 0.96f, 1.0f, 1.0f},
      .metallic = 0.0f,
      .roughness = 0.2f,
      .emissive = {1.2f, 1.2f, 1.15f},
  });

  const uint32_t mat_min_x_alliance = blue_on_pos_x ? mat_red_wall : mat_blue_wall;
  const uint32_t mat_max_x_alliance = blue_on_pos_x ? mat_blue_wall : mat_red_wall;

  // 1. Textured FRC Field Carpet (z = 0) & Outer Concrete Venue Floor (z = -0.005)
  b.AddQuad(mat_carpet, {x0, y0, 0.0}, {x1, y0, 0.0}, {x1, y1, 0.0},
            {x0, y1, 0.0}, {0.0, 0.0, 1.0}, {0.0f, 0.0f},
            {static_cast<float>(field_l), 0.0f},
            {static_cast<float>(field_l), static_cast<float>(field_w)},
            {0.0f, static_cast<float>(field_w)});

  const double vx0 = x0 - kVenueFloorMarginM;
  const double vx1 = x1 + kVenueFloorMarginM;
  const double vy0 = y0 - kVenueFloorMarginM;
  const double vy1 = y1 + kVenueFloorMarginM;
  constexpr double kConcreteDropM = -0.006;
  b.AddQuad(mat_concrete, {vx0, vy0, kConcreteDropM}, {vx1, vy0, kConcreteDropM},
            {vx1, vy1, kConcreteDropM}, {vx0, vy1, kConcreteDropM},
            {0.0, 0.0, 1.0}, {0.0f, 0.0f},
            {static_cast<float>(vx1 - vx0), 0.0f},
            {static_cast<float>(vx1 - vx0), static_cast<float>(vy1 - vy0)},
            {0.0f, static_cast<float>(vy1 - vy0)});

  // 2. Perimeter Alliance Walls (x = x0 - backset, x = x1 + backset)
  auto add_alliance_wall = [&](double wx_inner, double outward_sign,
                               uint32_t mat_panel) {
    const double wx_a = (outward_sign < 0.0) ? (wx_inner - kAllianceWallThickM)
                                             : wx_inner;
    const double wx_b = wx_a + kAllianceWallThickM;
    // Kickplate
    b.AddBox(mat_dark_steel, wx_a, wx_b, y0, y1, 0.0, kAllianceWallKickplateZM);
    // Solid colored alliance driver station wall
    b.AddBox(mat_panel, wx_a, wx_b, y0, y1, kAllianceWallKickplateZM,
             kAllianceWallSolidTopZM);
    // Horizontal aluminum sill bar
    constexpr double kSillThickM = 0.05;
    b.AddBox(mat_aluminum, wx_a - 0.008, wx_b + 0.008, y0, y1,
             kAllianceWallSolidTopZM, kAllianceWallSolidTopZM + kSillThickM);
    // Translucent polycarbonate upper glass window
    const double glass_mid = 0.5 * (wx_a + wx_b);
    constexpr double kGlassHalfThickM = 0.008;
    b.AddBox(mat_polycarb, glass_mid - kGlassHalfThickM,
             glass_mid + kGlassHalfThickM, y0, y1,
             kAllianceWallSolidTopZM + kSillThickM, kAllianceWallGlassTopZM);
    // Top aluminum header rail
    b.AddBox(mat_aluminum, wx_a, wx_b, y0, y1, kAllianceWallGlassTopZM,
             kAllianceWallHeaderTopZM);
    // Vertical aluminum stanchions separating driver station bays
    const int bays =
        std::max(1, static_cast<int>(std::round(field_w / kAllianceWallBaySpacingM)));
    for (int i = 0; i <= bays; ++i) {
      const double py =
          y0 + field_w * static_cast<double>(i) / static_cast<double>(bays);
      const double half_pw = 0.5 * kAllianceWallPostWidthM;
      b.AddBox(mat_aluminum, wx_a - 0.006, wx_b + 0.006, py - half_pw,
               py + half_pw, 0.0, kAllianceWallHeaderTopZM);
    }
  };
  add_alliance_wall(x0 - kWallBacksetM, -1.0, mat_min_x_alliance);
  add_alliance_wall(x1 + kWallBacksetM, +1.0, mat_max_x_alliance);

  // 3. Side Guardrails (y = y0 - backset, y = y1 + backset)
  auto add_guardrail = [&](double wy_inner, double outward_sign) {
    const double wy_a = (outward_sign < 0.0) ? (wy_inner - kGuardrailThickM)
                                             : wy_inner;
    const double wy_b = wy_a + kGuardrailThickM;
    b.AddBox(mat_dark_steel, x0, x1, wy_a, wy_b, 0.0, kGuardrailKickplateZM);
    b.AddBox(mat_aluminum, x0, x1, wy_a, wy_b, kGuardrailKickplateZM,
             kGuardrailLowerTopZM);
    const double glass_mid = 0.5 * (wy_a + wy_b);
    constexpr double kGlassHalfThickM = 0.007;
    b.AddBox(mat_polycarb, x0, x1, glass_mid - kGlassHalfThickM,
             glass_mid + kGlassHalfThickM, kGuardrailLowerTopZM,
             kGuardrailGlassTopZM);
    b.AddBox(mat_aluminum, x0, x1, wy_a, wy_b, kGuardrailGlassTopZM,
             kGuardrailHeaderTopZM);
    const int spans =
        std::max(1, static_cast<int>(std::round(field_l / kGuardrailPostSpacingM)));
    for (int i = 0; i <= spans; ++i) {
      const double px =
          x0 + field_l * static_cast<double>(i) / static_cast<double>(spans);
      const double half_pw = 0.5 * kGuardrailPostWidthM;
      b.AddBox(mat_aluminum, px - half_pw, px + half_pw, wy_a - 0.005,
               wy_b + 0.005, 0.0, kGuardrailHeaderTopZM);
    }
  };
  add_guardrail(y0 - kWallBacksetM, -1.0);
  add_guardrail(y1 + kWallBacksetM, +1.0);

  // 4. Layout-Driven Interior Structures (Hubs, Trench Arches, Tag Stands)
  struct StructureFootprint {
    double x0, x1, y0, y1;
  };
  std::vector<StructureFootprint> footprints;

  std::vector<const FieldTag*> interior;
  interior.reserve(layout.tags.size());
  for (const auto& t : layout.tags) {
    const double tx = t.wpi_pose.x_m;
    const double ty = t.wpi_pose.y_m;
    const bool near_perim =
        (tx < x0 + kPerimeterTagMarginM || tx > x1 - kPerimeterTagMarginM ||
         ty < y0 + kPerimeterTagMarginM || ty > y1 - kPerimeterTagMarginM);
    if (!near_perim) interior.push_back(&t);
  }

  std::vector<bool> visited(interior.size(), false);
  for (size_t i = 0; i < interior.size(); ++i) {
    if (visited[i]) continue;
    std::vector<const FieldTag*> cluster;
    std::vector<size_t> stack = {i};
    visited[i] = true;
    while (!stack.empty()) {
      const size_t cur = stack.back();
      stack.pop_back();
      cluster.push_back(interior[cur]);
      for (size_t j = 0; j < interior.size(); ++j) {
        if (visited[j]) continue;
        const double d = std::hypot(
            interior[cur]->wpi_pose.x_m - interior[j]->wpi_pose.x_m,
            interior[cur]->wpi_pose.y_m - interior[j]->wpi_pose.y_m);
        if (d <= kInteriorClusterDistM) {
          visited[j] = true;
          stack.push_back(j);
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
    const double mid_x = 0.5 * (cx_min + cx_max);
    const double mid_y = 0.5 * (cy_min + cy_max);
    const uint32_t side_alliance_mat =
        (mid_x >= cx) ? mat_max_x_alliance : mat_min_x_alliance;

    if (cluster.size() >= 4u && span_x >= kHubMinSpanM &&
        span_y >= kHubMinSpanM) {
      // Multi-face Scoring Hub / Tower (e.g. 2026 REBUILT Red/Blue Hubs).
      const double hx0 = cx_min + kHubInsetM;
      const double hx1 = cx_max - kHubInsetM;
      const double hy0 = cy_min + kHubInsetM;
      const double hy1 = cy_max - kHubInsetM;
      const double z_top = cz_max + kHubExtraTopM;
      const double z_rim_bot = std::max(kHubSkirtHeightM + 0.20,
                                        z_top - kHubRimHeightM);
      // Dark steel bumper base skirt
      b.AddBox(mat_dark_steel, hx0, hx1, hy0, hy1, 0.0, kHubSkirtHeightM);
      // Main structural hub core
      b.AddBox(mat_hub_body, hx0, hx1, hy0, hy1, kHubSkirtHeightM, z_rim_bot);
      // Alliance-colored upper collar rim
      b.AddBox(side_alliance_mat, hx0 - 0.012, hx1 + 0.012, hy0 - 0.012,
               hy1 + 0.012, z_rim_bot, z_top);
      // Corner anodized aluminum columns
      const std::array<std::pair<double, double>, 4> corners = {{
          {hx0, hy0}, {hx1, hy0}, {hx1, hy1}, {hx0, hy1},
      }};
      for (const auto& [px, py] : corners) {
        b.AddBox(mat_aluminum, px - kHubCornerPostHalfM,
                 px + kHubCornerPostHalfM, py - kHubCornerPostHalfM,
                 py + kHubCornerPostHalfM, 0.0, z_top + 0.02);
      }
      // Recessed upper goal lip accent
      if ((hx1 - hx0) > 2.5 * kHubChuteInsetM &&
          (hy1 - hy0) > 2.5 * kHubChuteInsetM) {
        b.AddBox(mat_dark_steel, hx0 + kHubChuteInsetM, hx1 - kHubChuteInsetM,
                 hy0 + kHubChuteInsetM, hy1 - kHubChuteInsetM, z_top,
                 z_top + kHubChuteDepthM);
      }
      footprints.push_back({hx0, hx1, hy0, hy1});
    } else if (cluster.size() == 2u &&
               std::hypot(span_x, span_y) <= kTrenchMaxSpanM) {
      // Back-to-back Trench Arch / Truss Barrier.
      const double avg_z = cz_sum / static_cast<double>(cluster.size());
      const double z_top = avg_z + kTrenchBeamExtraTopM;
      const double z_bot = std::max(kTrenchBeamMinBotZM, avg_z - kTrenchBeamExtraTopM);
      if (span_x >= span_y) {
        const double ht = std::max(kTrenchMinHalfThickM, 0.5 * span_x - kTrenchInsetM);
        const double hw = kTrenchBeamHalfWidthM;
        b.AddBox(side_alliance_mat, mid_x - ht, mid_x + ht, mid_y - hw,
                 mid_y + hw, z_bot, z_top, {1.0f, 1.0f, 1.0f, 1.0f},
                 /*include_bottom=*/true);
        // Aluminum horizontal trim rails & vertical support legs
        b.AddBox(mat_aluminum, mid_x - ht - 0.008, mid_x + ht + 0.008,
                 mid_y - hw, mid_y + hw, z_top - 0.04, z_top + 0.02);
        b.AddBox(mat_aluminum, mid_x - ht - kTrenchPillarExtraThickM,
                 mid_x + ht + kTrenchPillarExtraThickM, mid_y - hw,
                 mid_y - hw + kTrenchPillarWidthM, 0.0, z_top + 0.02);
        b.AddBox(mat_aluminum, mid_x - ht - kTrenchPillarExtraThickM,
                 mid_x + ht + kTrenchPillarExtraThickM,
                 mid_y + hw - kTrenchPillarWidthM, mid_y + hw, 0.0,
                 z_top + 0.02);
        footprints.push_back({mid_x - 0.25, mid_x + 0.25, mid_y - hw, mid_y + hw});
      } else {
        const double hty = std::max(kTrenchMinHalfThickM, 0.5 * span_y - kTrenchInsetM);
        const double hw = kTrenchBeamHalfWidthM;
        b.AddBox(side_alliance_mat, mid_x - hw, mid_x + hw, mid_y - hty,
                 mid_y + hty, z_bot, z_top, {1.0f, 1.0f, 1.0f, 1.0f},
                 /*include_bottom=*/true);
        b.AddBox(mat_aluminum, mid_x - hw, mid_x + hw,
                 mid_y - hty - kTrenchPillarExtraThickM,
                 mid_y + hty + kTrenchPillarExtraThickM, z_top - 0.04,
                 z_top + 0.02);
        b.AddBox(mat_aluminum, mid_x - hw, mid_x - hw + kTrenchPillarWidthM,
                 mid_y - hty - kTrenchPillarExtraThickM,
                 mid_y + hty + kTrenchPillarExtraThickM, 0.0, z_top + 0.02);
        b.AddBox(mat_aluminum, mid_x + hw - kTrenchPillarWidthM, mid_x + hw,
                 mid_y - hty - kTrenchPillarExtraThickM,
                 mid_y + hty + kTrenchPillarExtraThickM, 0.0, z_top + 0.02);
        footprints.push_back({mid_x - hw, mid_x + hw, mid_y - 0.25, mid_y + 0.25});
      }
    } else {
      // Standalone mounting stand behind each interior AprilTag.
      for (const auto* t : cluster) {
        const auto T = t->wpi_pose.ToSE3();
        const Vec3d n{T.R[0], T.R[3], T.R[6]};
        const Vec3d tang{T.R[1], T.R[4], T.R[7]};
        const double back_x = T.t[0] - n[0] * kStandalonePanelBacksetM;
        const double back_y = T.t[1] - n[1] * kStandalonePanelBacksetM;
        const double z_top = t->wpi_pose.z_m + kStandalonePanelExtraTopM;
        const double hw = kStandalonePanelHalfWidthM;
        const double tk = kStandalonePanelThickM;
        // Front face (facing tag normal), back face, side faces, and top cap.
        const Vec3d f0{back_x - tang[0] * hw, back_y - tang[1] * hw, 0.0};
        const Vec3d f1{back_x + tang[0] * hw, back_y + tang[1] * hw, 0.0};
        const Vec3d f2{f1[0], f1[1], z_top};
        const Vec3d f3{f0[0], f0[1], z_top};
        const Vec3d b0{f0[0] - n[0] * tk, f0[1] - n[1] * tk, 0.0};
        const Vec3d b1{f1[0] - n[0] * tk, f1[1] - n[1] * tk, 0.0};
        const Vec3d b2{b1[0], b1[1], z_top};
        const Vec3d b3{b0[0], b0[1], z_top};
        const float w_f = static_cast<float>(2.0 * hw);
        const float h_f = static_cast<float>(z_top);
        const float tk_f = static_cast<float>(tk);
        b.AddQuad(mat_hub_body, f0, f1, f2, f3, n, {0, 0}, {w_f, 0},
                  {w_f, h_f}, {0, h_f});
        b.AddQuad(mat_hub_body, b1, b0, b3, b2, {-n[0], -n[1], -n[2]},
                  {0, 0}, {w_f, 0}, {w_f, h_f}, {0, h_f});
        b.AddQuad(mat_aluminum, b0, f0, f3, b3,
                  {-tang[0], -tang[1], -tang[2]}, {0, 0}, {tk_f, 0},
                  {tk_f, h_f}, {0, h_f});
        b.AddQuad(mat_aluminum, f1, b1, b2, f2, tang, {0, 0}, {tk_f, 0},
                  {tk_f, h_f}, {0, h_f});
        b.AddQuad(mat_aluminum, f3, f2, b2, b3, {0.0, 0.0, 1.0}, {0, 0},
                  {w_f, 0}, {w_f, tk_f}, {0, tk_f});
        // Grounded pedestal foot
        b.AddBox(mat_dark_steel, back_x - kStandaloneBaseHalfDepthM,
                 back_x + kStandaloneBaseHalfDepthM,
                 back_y - kStandaloneBaseHalfDepthM,
                 back_y + kStandaloneBaseHalfDepthM, 0.0,
                 kStandaloneBaseHeightM);
        footprints.push_back({back_x - 0.35, back_x + 0.35, back_y - 0.35,
                              back_y + 0.35});
      }
    }
  }

  // 5. Colored FRC Game Pieces scattered symmetrically on the field carpet.
  auto is_clear_of_structures = [&](double px, double py) -> bool {
    for (const auto& fp : footprints) {
      if (px >= fp.x0 - kGamePieceClearanceM &&
          px <= fp.x1 + kGamePieceClearanceM &&
          py >= fp.y0 - kGamePieceClearanceM &&
          py <= fp.y1 + kGamePieceClearanceM) {
        return false;
      }
    }
    return true;
  };

  // Center-line row + symmetric alliance zone game pieces for rich foreground cues.
  const std::array<std::pair<double, double>, 12> piece_offsets = {{
      {0.0, -2.4},  {0.0, -1.2},  {0.0, 0.0},   {0.0, 1.2},   {0.0, 2.4},
      {-2.2, -1.8}, {-2.2, 1.8},  {2.2, -1.8},  {2.2, 1.8},
      {-4.6, -2.1}, {-4.6, 2.1},  {4.6, 0.0},
  }};
  for (const auto& [ox, oy] : piece_offsets) {
    const double gx = cx + ox;
    const double gy = cy + oy;
    if (gx > x0 + 0.8 && gx < x1 - 0.8 && gy > y0 + 0.8 && gy < y1 - 0.8 &&
        is_clear_of_structures(gx, gy)) {
      b.AddSphere(mat_game_piece, gx, gy, kGamePieceRadiusM, kGamePieceRadiusM,
                  kGamePieceLatSegs, kGamePieceLonSegs);
    }
  }

  // 6. Dark Arena Perimeter Backdrop Walls & Overhead Stadium Light Panels.
  b.AddBox(mat_arena_wall, vx0 - kVenueWallThickM, vx0, vy0, vy1, 0.0,
           kVenueWallHeightM);
  b.AddBox(mat_arena_wall, vx1, vx1 + kVenueWallThickM, vy0, vy1, 0.0,
           kVenueWallHeightM);
  b.AddBox(mat_arena_wall, vx0, vx1, vy0 - kVenueWallThickM, vy0, 0.0,
           kVenueWallHeightM);
  b.AddBox(mat_arena_wall, vx0, vx1, vy1, vy1 + kVenueWallThickM, 0.0,
           kVenueWallHeightM);
  // Subtle mid-height arena banner bands for indoor gymnasium depth perspective.
  constexpr double kBannerInsetM = 0.04;
  b.AddBox(mat_arena_banner, vx0, vx0 + kBannerInsetM, vy0 + 1.0, vy1 - 1.0,
           kVenueBannerBotZM, kVenueBannerTopZM);
  b.AddBox(mat_arena_banner, vx1 - kBannerInsetM, vx1, vy0 + 1.0, vy1 - 1.0,
           kVenueBannerBotZM, kVenueBannerTopZM);
  b.AddBox(mat_arena_banner, vx0 + 1.0, vx1 - 1.0, vy0, vy0 + kBannerInsetM,
           kVenueBannerBotZM, kVenueBannerTopZM);
  b.AddBox(mat_arena_banner, vx0 + 1.0, vx1 - 1.0, vy1 - kBannerInsetM, vy1,
           kVenueBannerBotZM, kVenueBannerTopZM);

  // Overhead stadium light fixtures (emissive white rectangles).
  for (int ix = 0; ix < kVenueLightCountX; ++ix) {
    const double lx =
        x0 + field_l * (static_cast<double>(ix) + 0.5) /
                 static_cast<double>(kVenueLightCountX);
    for (int iy = 0; iy < kVenueLightCountY; ++iy) {
      const double ly =
          y0 + field_w * (static_cast<double>(iy) + 0.5) /
                   static_cast<double>(kVenueLightCountY);
      b.AddBox(mat_light_panel, lx - kVenueLightHalfLenM,
               lx + kVenueLightHalfLenM, ly - kVenueLightHalfWidM,
               ly + kVenueLightHalfWidM, kVenueCeilingLightZM,
               kVenueCeilingLightZM + kVenueLightThickM,
               {1.0f, 1.0f, 1.0f, 1.0f}, /*include_bottom=*/true);
    }
  }

  return b.Finalize();
}

}  // namespace vision
