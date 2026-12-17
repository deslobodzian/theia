#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/capture/camera_factory.hpp"
#include "core/capture/gltf_loader.hpp"
#include "core/capture/metal_field_renderer.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/ml_backend.hpp"
#include "core/slam_mapper.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

constexpr int kRenderW = 640;
constexpr int kRenderH = 480;
constexpr size_t kBgraBytesPerPixel = 4u;
constexpr int64_t kTestBaseNs = 2'000'000'000'000LL;

void AppendLeU32(std::vector<uint8_t>& buf, uint32_t v) {
  buf.push_back(static_cast<uint8_t>(v & 0xFFu));
  buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
  buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
  buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void AppendLeU16(std::vector<uint8_t>& buf, uint16_t v) {
  buf.push_back(static_cast<uint8_t>(v & 0xFFu));
  buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void AppendLeF32(std::vector<uint8_t>& buf, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  AppendLeU32(buf, bits);
}

// Builds a valid glTF 2.0 .glb binary buffer from a JSON document and raw BIN bytes.
std::vector<uint8_t> PackGlb(const nlohmann::json& doc,
                             std::vector<uint8_t> bin) {
  std::string json_str = doc.dump();
  while ((json_str.size() % 4u) != 0u) json_str.push_back(' ');
  while ((bin.size() % 4u) != 0u) bin.push_back(0u);

  const uint32_t total_len =
      static_cast<uint32_t>(kGlbHeaderBytes + kGlbChunkHeaderBytes +
                            json_str.size() +
                            (bin.empty() ? 0u : (kGlbChunkHeaderBytes + bin.size())));
  std::vector<uint8_t> out;
  out.reserve(total_len);
  AppendLeU32(out, kGlbMagic);
  AppendLeU32(out, kGlbVersion2);
  AppendLeU32(out, total_len);
  // JSON chunk
  AppendLeU32(out, static_cast<uint32_t>(json_str.size()));
  AppendLeU32(out, kGlbChunkTypeJson);
  out.insert(out.end(), json_str.begin(), json_str.end());
  // Optional BIN chunk
  if (!bin.empty()) {
    AppendLeU32(out, static_cast<uint32_t>(bin.size()));
    AppendLeU32(out, kGlbChunkTypeBin);
    out.insert(out.end(), bin.begin(), bin.end());
  }
  return out;
}

// Builds a minimal glTF 2.0 .glb containing a single quad (2 triangles) from
// 4 glTF-space vertices, optional node translation, and optional asset.extras.
std::vector<uint8_t> MakeQuadGlb(
    const std::array<std::array<float, 3>, 4>& verts,
    std::array<double, 3> translation = {0.0, 0.0, 0.0},
    bool mark_z_up = false) {
  std::vector<uint8_t> bin;
  for (const auto& v : verts) {
    AppendLeF32(bin, v[0]);
    AppendLeF32(bin, v[1]);
    AppendLeF32(bin, v[2]);
  }
  const size_t idx_offset = bin.size();  // 48 bytes (4-byte aligned)
  const std::array<uint16_t, 6> idx = {0, 1, 2, 0, 2, 3};
  for (uint16_t i : idx) AppendLeU16(bin, i);

  nlohmann::json asset = {{"version", "2.0"}};
  if (mark_z_up) asset["extras"] = {{"z_up", true}};

  const nlohmann::json doc = {
      {"asset", asset},
      {"scene", 0},
      {"scenes", {{{"nodes", {0}}}}},
      {"nodes", {{{"mesh", 0}, {"translation", translation}}}},
      {"materials",
       {{{"name", "test_panel"},
         {"pbrMetallicRoughness",
          {{"baseColorFactor", {0.2, 0.5, 0.85, 1.0}},
           {"metallicFactor", 0.1},
           {"roughnessFactor", 0.6}}}}}},
      {"meshes",
       {{{"primitives",
          {{{"attributes", {{"POSITION", 0}}},
            {"indices", 1},
            {"material", 0},
            {"mode", 4}}}}}}},
      {"buffers", {{{"byteLength", bin.size()}}}},
      {"bufferViews",
       {
           {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}},
           {{"buffer", 0}, {"byteOffset", idx_offset}, {"byteLength", 12}},
       }},
      {"accessors",
       {
           {{"bufferView", 0},
            {"componentType", 5126},
            {"count", 4},
            {"type", "VEC3"}},
           {{"bufferView", 1},
            {"componentType", 5123},
            {"count", 6},
            {"type", "SCALAR"}},
       }},
  };
  return PackGlb(doc, std::move(bin));
}

// ============================================================================
// 1. glTF 2.0 .glb Loader Tests
// ============================================================================

TEST(GltfLoaderTest, ParsesValidMinimalGlbAndTransformsYUpToNwuZUp) {
  // Quad in glTF Y-up: X in [0, 1], Y in [0, 2] (height), Z = 3 (forward).
  const std::array<std::array<float, 3>, 4> quad = {{
      {0.0f, 0.0f, 3.0f},
      {1.0f, 0.0f, 3.0f},
      {1.0f, 2.0f, 3.0f},
      {0.0f, 2.0f, 3.0f},
  }};
  const auto glb = MakeQuadGlb(quad, {0.5, 1.0, 2.0}, /*mark_z_up=*/false);

  // Without field alignment: glTF (x+0.5, y+1.0, z+2.0) -> NWU (z+2.0, x+0.5, y+1.0).
  FieldSceneMesh mesh;
  std::string err;
  GlbLoadOptions opts;
  opts.align_to_field_bounds = false;
  ASSERT_TRUE(LoadGlbFromBytes(glb, opts, &mesh, &err)) << err;
  EXPECT_FALSE(mesh.is_procedural);
  EXPECT_EQ(mesh.indices.size(), 6u);
  EXPECT_EQ(mesh.submeshes.size(), 1u);
  EXPECT_NEAR(mesh.bounds_min_m[0], 5.0f, 1e-4f);  // glTF Z = 3+2 -> NWU X = 5
  EXPECT_NEAR(mesh.bounds_min_m[1], 0.5f, 1e-4f);  // glTF X = 0+0.5 -> NWU Y = 0.5
  EXPECT_NEAR(mesh.bounds_max_m[1], 1.5f, 1e-4f);  // glTF X = 1+0.5 -> NWU Y = 1.5
  EXPECT_NEAR(mesh.bounds_min_m[2], 1.0f, 1e-4f);  // glTF Y = 0+1 -> NWU Z = 1
  EXPECT_NEAR(mesh.bounds_max_m[2], 3.0f, 1e-4f);  // glTF Y = 2+1 -> NWU Z = 3

  // Auto-computed flat normals are finite unit vectors along +/- X_nwu.
  for (const auto& v : mesh.vertices) {
    const float nlen = std::sqrt(v.normal[0] * v.normal[0] +
                                 v.normal[1] * v.normal[1] +
                                 v.normal[2] * v.normal[2]);
    EXPECT_NEAR(nlen, 1.0f, 1e-4f);
    EXPECT_NEAR(std::abs(v.normal[0]), 1.0f, 1e-4f);
  }

  // With asset.extras.z_up = true: preserves native Z-up coordinates!
  const auto zup_glb = MakeQuadGlb(quad, {0.0, 0.0, 0.0}, /*mark_z_up=*/true);
  FieldSceneMesh zup_mesh;
  ASSERT_TRUE(LoadGlbFromBytes(zup_glb, opts, &zup_mesh, &err)) << err;
  EXPECT_NEAR(zup_mesh.bounds_min_m[0], 0.0f, 1e-4f);
  EXPECT_NEAR(zup_mesh.bounds_max_m[0], 1.0f, 1e-4f);
  EXPECT_NEAR(zup_mesh.bounds_max_m[1], 2.0f, 1e-4f);
  EXPECT_NEAR(zup_mesh.bounds_min_m[2], 3.0f, 1e-4f);

  // With asset.extras.coordinateSystem == "z_up": also preserves native Z-up!
  {
    std::vector<uint8_t> bin;
    for (const auto& v : quad) {
      AppendLeF32(bin, v[0]);
      AppendLeF32(bin, v[1]);
      AppendLeF32(bin, v[2]);
    }
    const size_t idx_offset = bin.size();
    for (uint16_t i : std::array<uint16_t, 6>{0, 1, 2, 0, 2, 3}) {
      AppendLeU16(bin, i);
    }
    const nlohmann::json doc = {
        {"asset", {{"version", "2.0"}, {"extras", {{"coordinateSystem", "z_up"}}}}},
        {"meshes",
         {{{"primitives",
            {{{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"mode", 4}}}}}}},
        {"buffers", {{{"byteLength", bin.size()}}}},
        {"bufferViews",
         {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}},
          {{"buffer", 0}, {"byteOffset", idx_offset}, {"byteLength", 12}}}},
        {"accessors",
         {{{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
          {{"bufferView", 1}, {"componentType", 5123}, {"count", 6}, {"type", "SCALAR"}}}},
    };
    FieldSceneMesh coord_zup_mesh;
    ASSERT_TRUE(LoadGlbFromBytes(PackGlb(doc, std::move(bin)), opts,
                                 &coord_zup_mesh, &err))
        << err;
    EXPECT_NEAR(coord_zup_mesh.bounds_min_m[0], 0.0f, 1e-4f);
    EXPECT_NEAR(coord_zup_mesh.bounds_max_m[0], 1.0f, 1e-4f);
    EXPECT_NEAR(coord_zup_mesh.bounds_max_m[1], 2.0f, 1e-4f);
    EXPECT_NEAR(coord_zup_mesh.bounds_min_m[2], 3.0f, 1e-4f);
  }

  // Aligning to FieldLayout centers XY and grounds min_z to 0.0 m.
  const FieldLayout layout = MakeDefaultDemoFieldLayout();
  GlbLoadOptions align_opts;
  align_opts.align_layout = &layout;
  align_opts.align_to_field_bounds = true;
  FieldSceneMesh aligned;
  ASSERT_TRUE(LoadGlbFromBytes(glb, align_opts, &aligned, &err)) << err;
  const double mid_x = 0.5 * (aligned.bounds_min_m[0] + aligned.bounds_max_m[0]);
  const double mid_y = 0.5 * (aligned.bounds_min_m[1] + aligned.bounds_max_m[1]);
  EXPECT_NEAR(mid_x, 0.5 * (layout.min_x_m() + layout.max_x_m()), 1e-3);
  EXPECT_NEAR(mid_y, 0.5 * (layout.min_y_m() + layout.max_y_m()), 1e-3);
  EXPECT_NEAR(aligned.bounds_min_m[2], 0.0f, 1e-4f);
}

TEST(GltfLoaderTest,
     AutoDetectsNativeZUpCadFieldAndPreservesOriginCenterWithAsymmetricProps) {
  // Simulate an Onshape PTC Z-up FRC field (no asset.extras.z_up!) with:
  //   - Carpet spanning X=[-11, +11], Y=[-4.5, +4.5], Z=0
  //   - Asymmetric scoring table at X=[-3, +3], Y=[+5.5, +6.25], Z=0.9
  //   - Hub post at X=-4.25, Y=0.0, Z=[0.0, 3.0]
  // Without origin-centered preservation, the asymmetric table would shift the
  // entire field ~0.87 m in -Y off every AprilTag!
  std::vector<uint8_t> bin;
  const std::vector<std::array<float, 3>> verts = {
      // Carpet quad at Z = 0
      {-11.0f, -4.5f, 0.0f}, {11.0f, -4.5f, 0.0f}, {11.0f, 4.5f, 0.0f}, {-11.0f, 4.5f, 0.0f},
      // Asymmetric sideline scoring table at Y in [5.5, 6.25], Z = 0.9
      {-3.0f, 5.5f, 0.9f}, {3.0f, 5.5f, 0.9f}, {3.0f, 6.25f, 0.9f}, {-3.0f, 6.25f, 0.9f},
      // Vertical Hub wall at X = -4.25, Y in [-0.5, 0.5], Z in [0, 3.0]
      {-4.25f, -0.5f, 0.0f}, {-4.25f, 0.5f, 0.0f}, {-4.25f, 0.5f, 3.0f}, {-4.25f, -0.5f, 3.0f},
  };
  for (const auto& v : verts) {
    AppendLeF32(bin, v[0]);
    AppendLeF32(bin, v[1]);
    AppendLeF32(bin, v[2]);
  }
  const size_t idx_off = bin.size();
  const std::array<uint16_t, 18> indices = {
      0, 1, 2, 0, 2, 3,
      4, 5, 6, 4, 6, 7,
      8, 9, 10, 8, 10, 11,
  };
  for (uint16_t i : indices) AppendLeU16(bin, i);

  const nlohmann::json doc = {
      {"asset", {{"version", "2.0"}, {"generator", "ONSHAPE BY PTC INC"}}},
      {"meshes",
       {{{"primitives",
          {{{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"mode", 4}}}}}}},
      {"buffers", {{{"byteLength", bin.size()}}}},
      {"bufferViews",
       {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", verts.size() * 12u}},
        {{"buffer", 0}, {"byteOffset", idx_off}, {"byteLength", indices.size() * 2u}}}},
      {"accessors",
       {{{"bufferView", 0},
         {"componentType", 5126},
         {"count", verts.size()},
         {"type", "VEC3"}},
        {{"bufferView", 1},
         {"componentType", 5123},
         {"count", indices.size()},
         {"type", "SCALAR"}}}},
  };
  const auto glb = PackGlb(doc, std::move(bin));

  FieldLayout rebuilt;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-andymark.json",
                                      kFrcAprilTagSizeM, &rebuilt, &err))
      << err;

  GlbLoadOptions opts;
  opts.align_layout = &rebuilt;
  opts.align_to_field_bounds = true;
  FieldSceneMesh mesh;
  ASSERT_TRUE(LoadGlbFromBytes(glb, opts, &mesh, &err)) << err;

  // Must auto-detect native Z-up (NOT tip the 22 m field on its side) AND keep
  // CAD origin (0, 0, 0) unshifted despite asymmetric scoring table at Y=+6.25!
  EXPECT_NEAR(mesh.bounds_min_m[0], -11.0f, 1e-3f);
  EXPECT_NEAR(mesh.bounds_max_m[0], 11.0f, 1e-3f);
  EXPECT_NEAR(mesh.bounds_min_m[1], -4.5f, 1e-3f);
  EXPECT_NEAR(mesh.bounds_max_m[1], 6.25f, 1e-3f);
  EXPECT_NEAR(mesh.bounds_min_m[2], 0.0f, 1e-3f);
  EXPECT_NEAR(mesh.bounds_max_m[2], 3.0f, 1e-3f);

  // Aligning the exact same origin-centered Z-up CAD to a legacy blue_wall layout
  // translates cleanly by (+L/2, +W/2, 0).
  const FieldLayout legacy = MakeDefaultDemoFieldLayout();
  opts.align_layout = &legacy;
  FieldSceneMesh legacy_mesh;
  ASSERT_TRUE(LoadGlbFromBytes(glb, opts, &legacy_mesh, &err)) << err;
  EXPECT_NEAR(legacy_mesh.bounds_min_m[0], -11.0f + 0.5f * legacy.length_m, 1e-2f);
  EXPECT_NEAR(legacy_mesh.bounds_min_m[1], -4.5f + 0.5f * legacy.width_m, 1e-2f);
}

TEST(GltfLoaderTest, RejectsCorruptTruncatedBadMagicAndOobGlbFailClosed) {
  FieldSceneMesh mesh;
  std::string err;
  GlbLoadOptions opts;

  // 1. Too short
  const std::vector<uint8_t> tiny = {1, 2, 3, 4};
  EXPECT_FALSE(LoadGlbFromBytes(tiny, opts, &mesh, &err));
  EXPECT_FALSE(err.empty());

  // 2. Bad magic
  auto valid = MakeQuadGlb(
      {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}});
  auto bad_magic = valid;
  bad_magic[0] = 'X';
  EXPECT_FALSE(LoadGlbFromBytes(bad_magic, opts, &mesh, &err));

  // 3. Unsupported version
  auto bad_ver = valid;
  bad_ver[4] = 1u;
  EXPECT_FALSE(LoadGlbFromBytes(bad_ver, opts, &mesh, &err));

  // 4. Truncated container
  auto truncated = valid;
  truncated.resize(valid.size() - 8u);
  EXPECT_FALSE(LoadGlbFromBytes(truncated, opts, &mesh, &err));

  // 5. Out-of-bounds vertex index
  {
    std::vector<uint8_t> bin;
    for (int i = 0; i < 9; ++i) AppendLeF32(bin, static_cast<float>(i));
    const size_t idx_off = bin.size();
    AppendLeU16(bin, 0);
    AppendLeU16(bin, 1);
    AppendLeU16(bin, 99);  // OOB (> 3 vertices)
    const nlohmann::json doc = {
        {"asset", {{"version", "2.0"}}},
        {"meshes",
         {{{"primitives",
            {{{"attributes", {{"POSITION", 0}}}, {"indices", 1}}}}}}},
        {"buffers", {{{"byteLength", bin.size()}}}},
        {"bufferViews",
         {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 36}},
          {{"buffer", 0}, {"byteOffset", idx_off}, {"byteLength", 6}}}},
        {"accessors",
         {{{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
          {{"bufferView", 1}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}}}},
    };
    const auto oob_glb = PackGlb(doc, std::move(bin));
    EXPECT_FALSE(LoadGlbFromBytes(oob_glb, opts, &mesh, &err));
  }

  // 6. Non-finite NaN vertex position
  {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const auto nan_glb = MakeQuadGlb(
        {{{nan_v, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}});
    EXPECT_FALSE(LoadGlbFromBytes(nan_glb, opts, &mesh, &err));
  }

  // 7. Cyclic node graph
  {
    const nlohmann::json doc = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", {{{"nodes", {0}}}}},
        {"nodes", {{{"children", {0}}}}},
        {"meshes", {{{"primitives", nlohmann::json::array()}}}},
    };
    const auto cyc_glb = PackGlb(doc, {});
    EXPECT_FALSE(LoadGlbFromBytes(cyc_glb, opts, &mesh, &err));
  }
}

TEST(GltfLoaderTest, BuildsRichMultiMaterialProceduralFieldMesh) {
  FieldLayout rebuilt;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &rebuilt, &err))
      << err;

  const FieldSceneMesh mesh = BuildProceduralFieldSceneMesh(rebuilt);
  EXPECT_TRUE(mesh.is_procedural);
  EXPECT_GT(mesh.vertices.size(), 500u);
  EXPECT_GT(mesh.indices.size(), 1500u);
  EXPECT_GE(mesh.materials.size(), 8u);
  EXPECT_GE(mesh.submeshes.size(), 6u);

  // Verify opaque submeshes come strictly before alpha_blend submeshes.
  bool seen_blend = false;
  for (const auto& sm : mesh.submeshes) {
    ASSERT_LT(sm.material_index, mesh.materials.size());
    const bool is_blend = mesh.materials[sm.material_index].alpha_blend;
    if (is_blend) {
      seen_blend = true;
    } else {
      EXPECT_FALSE(seen_blend) << "opaque submesh emitted after alpha_blend";
    }
  }
  EXPECT_TRUE(seen_blend);

  // Verify all vertex attributes are finite.
  for (const auto& v : mesh.vertices) {
    EXPECT_TRUE(std::isfinite(v.position_m[0]));
    EXPECT_TRUE(std::isfinite(v.position_m[1]));
    EXPECT_TRUE(std::isfinite(v.position_m[2]));
    EXPECT_TRUE(std::isfinite(v.normal[0]));
    EXPECT_TRUE(std::isfinite(v.normal[1]));
    EXPECT_TRUE(std::isfinite(v.normal[2]));
  }
  EXPECT_GT(mesh.bounds_max_m[0] - mesh.bounds_min_m[0], rebuilt.length_m);
  EXPECT_GT(mesh.bounds_max_m[1] - mesh.bounds_min_m[1], rebuilt.width_m);
}

TEST(GltfLoaderTest,
     VertexClusteringDecimatesSphereAndPlanarBoxCleanlyPreservingBounds) {
  // 1. Build a high-poly synthetic UV sphere (~5,000 tris, radius = 0.075 m —
  //    matching an FRC Fuel ball).
  constexpr int kLatSegs = 50;
  constexpr int kLonSegs = 50;
  constexpr float kSphereRadiusM = 0.075f;
  std::vector<FieldVertex3D> sphere_verts;
  std::vector<uint32_t> sphere_indices;
  for (int lat = 0; lat <= kLatSegs; ++lat) {
    const double theta = std::numbers::pi * static_cast<double>(lat) / kLatSegs;
    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    for (int lon = 0; lon <= kLonSegs; ++lon) {
      const double phi =
          2.0 * std::numbers::pi * static_cast<double>(lon) / kLonSegs;
      const float nx = static_cast<float>(st * std::cos(phi));
      const float ny = static_cast<float>(st * std::sin(phi));
      const float nz = static_cast<float>(ct);
      sphere_verts.push_back(FieldVertex3D{
          .position_m = {nx * kSphereRadiusM, ny * kSphereRadiusM,
                         nz * kSphereRadiusM},
          .normal = {nx, ny, nz},
          .uv = {static_cast<float>(lon) / kLonSegs,
                 static_cast<float>(lat) / kLatSegs},
          .color = {0.9f, 0.7f, 0.1f, 1.0f},
      });
    }
  }
  for (int lat = 0; lat < kLatSegs; ++lat) {
    for (int lon = 0; lon < kLonSegs; ++lon) {
      const uint32_t a = static_cast<uint32_t>(lat * (kLonSegs + 1) + lon);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((lat + 1) * (kLonSegs + 1) + lon);
      const uint32_t d = c + 1u;
      sphere_indices.insert(sphere_indices.end(), {a, c, b, b, c, d});
    }
  }
  const size_t orig_sphere_tris = sphere_indices.size() / 3u;
  ASSERT_EQ(orig_sphere_tris, 5000u);

  VertexClusteringOptions vc_opts;
  vc_opts.target_triangles = 240u;
  std::string err;
  ASSERT_TRUE(
      DecimateMeshVertexClustering(sphere_verts, sphere_indices, vc_opts, &err))
      << err;
  const size_t dec_sphere_tris = sphere_indices.size() / 3u;
  EXPECT_LT(dec_sphere_tris, 600u);
  EXPECT_GT(dec_sphere_tris, 60u);
  EXPECT_EQ(sphere_indices.size() % 3u, 0u);

  // Verify zero NaN/OOB indices, unit normals, and preserved bounding sphere.
  std::array<float, 3> smin = {1e9f, 1e9f, 1e9f};
  std::array<float, 3> smax = {-1e9f, -1e9f, -1e9f};
  for (uint32_t idx : sphere_indices) {
    ASSERT_LT(idx, sphere_verts.size());
  }
  for (const auto& v : sphere_verts) {
    for (size_t k = 0; k < 3u; ++k) {
      ASSERT_TRUE(std::isfinite(v.position_m[k]));
      ASSERT_TRUE(std::isfinite(v.normal[k]));
      smin[k] = std::min(smin[k], v.position_m[k]);
      smax[k] = std::max(smax[k], v.position_m[k]);
    }
    const float nlen = std::sqrt(v.normal[0] * v.normal[0] +
                                 v.normal[1] * v.normal[1] +
                                 v.normal[2] * v.normal[2]);
    EXPECT_NEAR(nlen, 1.0f, 1e-3f);
  }
  for (size_t k = 0; k < 3u; ++k) {
    EXPECT_NEAR(smin[k], -kSphereRadiusM, 0.015f);
    EXPECT_NEAR(smax[k], kSphereRadiusM, 0.015f);
  }

  // 2. Subdivided planar grid at Z = 1.25 m (32x32 = 2,048 tris): decimation
  //    must reduce triangles while preserving exact Z = 1.25 plane & XY bounds.
  constexpr int kGridN = 32;
  constexpr float kPlaneZM = 1.25f;
  std::vector<FieldVertex3D> grid_verts;
  std::vector<uint32_t> grid_indices;
  for (int iy = 0; iy <= kGridN; ++iy) {
    for (int ix = 0; ix <= kGridN; ++ix) {
      grid_verts.push_back(FieldVertex3D{
          .position_m = {static_cast<float>(ix) / kGridN,
                         static_cast<float>(iy) / kGridN, kPlaneZM},
          .normal = {0.0f, 0.0f, 1.0f},
          .uv = {static_cast<float>(ix) / kGridN,
                 static_cast<float>(iy) / kGridN},
          .color = {1.0f, 1.0f, 1.0f, 1.0f},
      });
    }
  }
  for (int iy = 0; iy < kGridN; ++iy) {
    for (int ix = 0; ix < kGridN; ++ix) {
      const uint32_t a = static_cast<uint32_t>(iy * (kGridN + 1) + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((iy + 1) * (kGridN + 1) + ix);
      const uint32_t d = c + 1u;
      grid_indices.insert(grid_indices.end(), {a, b, c, b, d, c});
    }
  }
  VertexClusteringOptions plane_opts;
  plane_opts.cell_size_m = 0.25;
  ASSERT_TRUE(
      DecimateMeshVertexClustering(grid_verts, grid_indices, plane_opts, &err))
      << err;
  EXPECT_LT(grid_indices.size() / 3u, 100u);
  EXPECT_GE(grid_indices.size() / 3u, 8u);
  for (const auto& v : grid_verts) {
    EXPECT_NEAR(v.position_m[2], kPlaneZM, 1e-5f);
    EXPECT_NEAR(std::abs(v.normal[2]), 1.0f, 1e-4f);
  }

  // 3. Fail-closed checks on invalid options and OOB indices.
  std::vector<FieldVertex3D> bad_v = grid_verts;
  std::vector<uint32_t> bad_i = {0, 1, 999999u};
  EXPECT_FALSE(DecimateMeshVertexClustering(bad_v, bad_i, plane_opts, &err));
  EXPECT_FALSE(DecimateMeshVertexClustering(grid_verts, grid_indices,
                                            VertexClusteringOptions{}, &err));
}

// ============================================================================
// 2. Native Apple Silicon Metal PBR 3D Field Renderer Tests
// ============================================================================

TEST(MetalFieldRendererTest,
     RendersLitColorProceduralFieldWithExactAprilTagsMetricDepthAndOcclusion) {
  if (!IsMetalFieldRendererAvailable()) {
    GTEST_SKIP() << "Metal GPU unavailable on this host";
  }

  FieldLayout layout;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &layout, &err))
      << err;

  MetalFieldRenderer renderer;
  ASSERT_TRUE(renderer.IsAvailable());
  renderer.SetFieldLayout(layout);

  // Robot positioned in Red alliance zone facing +X toward the Red Hub
  // (tags 9 & 10 at x ~ -4.0 m, z ~ 1.12 m).
  const auto cam = gpu_apriltags::CameraModel::make_brown_conrady(
      520.0, 520.0, 320.0, 240.0, kRenderW, kRenderH, -0.05, 0.012, 0.0, 0.0);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -10.0, 0.0);
  const auto T_field_robot = MakeFieldRobotPose(-6.20, -0.05, 0.0, 0.0);

  SyntheticRenderOptions opts;
  opts.render_3d_field = true;
  std::vector<uint8_t> bgra;
  std::vector<float> depth_m;
  const auto rendered_tags = renderer.RenderFrame(
      layout, cam, ext, T_field_robot, opts, bgra, &depth_m);

  ASSERT_EQ(bgra.size(),
            static_cast<size_t>(kRenderW) * kRenderH * kBgraBytesPerPixel);
  ASSERT_EQ(depth_m.size(), static_cast<size_t>(kRenderW) * kRenderH);
  ASSERT_FALSE(rendered_tags.empty());

  // 1. Verify genuine color variety (distinct RGB channels, not flat grayscale).
  size_t colored_pixels = 0;
  double min_luma = 255.0;
  double max_luma = 0.0;
  for (size_t i = 0; i < static_cast<size_t>(kRenderW) * kRenderH; ++i) {
    const int b = bgra[i * 4u + 0u];
    const int g = bgra[i * 4u + 1u];
    const int r = bgra[i * 4u + 2u];
    const int chroma = std::max({std::abs(r - g), std::abs(g - b), std::abs(r - b)});
    if (chroma >= 12) ++colored_pixels;
    const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
    min_luma = std::min(min_luma, luma);
    max_luma = std::max(max_luma, luma);
  }
  EXPECT_GT(colored_pixels, 15'000u)
      << "Metal PBR render should contain colored field elements (walls/hub/pieces)";
  EXPECT_GT(max_luma - min_luma, 140.0);

  // 2. Verify ground-truth metric Z-buffer matches exact floor & AprilTag optical Z.
  const auto T_field_cam = T_field_robot.compose(ext.ToRobotFromCamera());
  const auto T_cam_field = T_field_cam.inverse();
  for (const auto& gt : rendered_tags) {
    const double cu = 0.25 * (gt.corners_px[0][0] + gt.corners_px[1][0] +
                              gt.corners_px[2][0] + gt.corners_px[3][0]);
    const double cv = 0.25 * (gt.corners_px[0][1] + gt.corners_px[1][1] +
                              gt.corners_px[2][1] + gt.corners_px[3][1]);
    const int px = std::clamp(static_cast<int>(std::lround(cu)), 0, kRenderW - 1);
    const int py = std::clamp(static_cast<int>(std::lround(cv)), 0, kRenderH - 1);
    const FieldTag* ft = layout.FindTag(gt.tag_id);
    ASSERT_NE(ft, nullptr);
    const double expected_z_m =
        T_cam_field.transform_point(ft->T_field_tag_at.t)[2];
    EXPECT_NEAR(depth_m[static_cast<size_t>(py) * kRenderW + px], expected_z_m,
                0.04)
        << "Tag " << gt.tag_id << " center depth mismatch";
  }

  // Open carpet pixel to the left of the Red Hub (px = 80, py = 460): hits z = 0.
  {
    const int px = 80;
    const int py = 460;
    const auto ray_cam = cam.unproject(px + 0.5, py + 0.5);
    const auto ray_field = gpu_apriltags::mat3_vec(T_field_cam.R, ray_cam);
    ASSERT_LT(ray_field[2], -0.05);
    const double analytic_floor_z_m = -T_field_cam.t[2] / ray_field[2];
    const float rendered_z_m = depth_m[static_cast<size_t>(py) * kRenderW + px];
    EXPECT_NEAR(rendered_z_m, analytic_floor_z_m, 0.04);
  }
  // Center-low pixel (px = 320, py = 450) hits the Red Hub front face (~x = -4.23 m).
  {
    const int px = 320;
    const int py = 450;
    const auto ray_cam = cam.unproject(px + 0.5, py + 0.5);
    const auto ray_field = gpu_apriltags::mat3_vec(T_field_cam.R, ray_cam);
    const FieldTag* tag9 = layout.FindTag(9);
    ASSERT_NE(tag9, nullptr);
    const double hub_front_x = tag9->wpi_pose.x_m + 0.018;
    const double analytic_hub_z_m = (hub_front_x - T_field_cam.t[0]) / ray_field[0];
    const float rendered_z_m = depth_m[static_cast<size_t>(py) * kRenderW + px];
    EXPECT_NEAR(rendered_z_m, analytic_hub_z_m, 0.03);
  }

  // 3. Verify VisionPipeline detects the rendered AprilTags accurately with low error!
  PipelineConfig pcfg;
  pcfg.camera_model = cam;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  pcfg.detector.backend = "cpu";
  VisionPipeline pipeline(pcfg);

  FrameMetadata meta;
  meta.width = kRenderW;
  meta.height = kRenderH;
  meta.stride = kRenderW * kBgraBytesPerPixel;
  meta.format = PixelFormat::kBgra8;
  meta.capture_time_ns = kTestBaseNs;
  meta.sequence_number = 1;
  const Frame frame = Frame::Owned(meta, bgra);
  const FrameResult res = pipeline.ProcessFrame(frame);

  EXPECT_GE(res.tags.size(), 1u);
  ASSERT_TRUE(res.pose.valid);
  EXPECT_NEAR(res.pose.pose_2d.x_m, -6.20, 0.05);
  EXPECT_NEAR(res.pose.pose_2d.y_m, -0.05, 0.05);
  EXPECT_NEAR(res.pose.pose_2d.yaw_rad, 0.0, 0.03);
  EXPECT_LT(res.pose.reproj_rms_px, 1.5);

  // 4. Verify .glb 3D depth-buffer occlusion blocks AprilTags behind a solid wall!
  // Place a huge solid wall directly 1.0 m in front of the camera (x = -4.95 m in Z-up).
  const std::filesystem::path tmp_glb =
      std::filesystem::path(testing::TempDir()) / "theia_test_occluder.glb";
  {
    // Native Z-up wall spanning x = [-5.0, -4.9], y = [-4.0, 4.0], z = [0.0, 3.0],
    // centered on the field by adding dummy corner points at field bounds? Even simpler:
    // put a huge wall across x = 0 in Z-up that sits right in front of the camera at x = -5.0
    // after field alignment: make a box spanning x in [-5.1, -4.9] and a tiny floor pin at
    // (+5.1) so centering keeps the wall at x = -5.0 m!
    const auto occluder_bytes = MakeQuadGlb(
        {{{-4.95f, -3.5f, 0.0f},
          {-4.95f, 3.5f, 0.0f},
          {-4.95f, 3.5f, 3.0f},
          {-4.95f, -3.5f, 3.0f}}},
        {0.0, 0.0, 0.0}, /*mark_z_up=*/true);
    // Note: LoadGlbFile aligns XY center to layout center (0, 0), so the wall
    // moves to x = 0.0 m; position the camera at x = -1.2 m facing +X toward Blue Hub
    // tags at x ~ +4.0 m so the x = 0.0 m wall sits squarely between camera and tags!
    std::ofstream out(tmp_glb, std::ios::binary);
    out.write(reinterpret_cast<const char*>(occluder_bytes.data()),
              static_cast<std::streamsize>(occluder_bytes.size()));
  }

  ASSERT_TRUE(renderer.LoadGlbFile(tmp_glb, &err)) << err;
  EXPECT_EQ(renderer.ActiveGlbPath(), tmp_glb.string());

  const auto T_robot_facing_wall = MakeFieldRobotPose(-1.40, 0.0, 0.0, 0.0);
  std::vector<uint8_t> occ_bgra;
  std::vector<float> occ_depth;
  const auto occ_tags = renderer.RenderFrame(
      layout, cam, ext, T_robot_facing_wall, opts, occ_bgra, &occ_depth);
  // Wall at x = 0.0 m is ~1.15 m in front of camera at x = -1.15 m -> center depth ~1.15 m!
  EXPECT_NEAR(occ_depth[static_cast<size_t>(kRenderH / 2) * kRenderW + (kRenderW / 2)],
              1.15f, 0.15f);
  // Tags behind x = 0.0 m must be completely occluded by the .glb wall!
  EXPECT_TRUE(occ_tags.empty());

  // Clearing .glb reverts back to procedural 3D field cleanly.
  renderer.ClearGlbFile();
  EXPECT_TRUE(renderer.ActiveGlbPath().empty());
  const auto restored_tags = renderer.RenderFrame(
      layout, cam, ext, T_field_robot, opts, bgra, &depth_m);
  EXPECT_FALSE(restored_tags.empty());

  std::error_code ec;
  std::filesystem::remove(tmp_glb, ec);
}

TEST(MetalFieldRendererTest, SyntheticCameraSourceEmitsBgra8AndHotSwapsGlb) {
  SyntheticCameraSource::Options opts;
  opts.source.camera_id = 7;
  opts.source.name = "sim_color_cam";
  opts.source.width = kRenderW;
  opts.source.height = kRenderH;
  opts.source.fps = 30.0;
  opts.source.format = PixelFormat::kBgra8;
  opts.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 240.0, kRenderW, kRenderH);
  opts.layout = MakeDefaultDemoFieldLayout();
  opts.render.render_3d_field = true;

  SyntheticCameraSource src(opts);

  // SupportedModes must advertise both BGRA8 and Gray8.
  const auto modes = src.SupportedModes();
  bool has_bgra = false;
  bool has_gray = false;
  for (const auto& m : modes) {
    if (m.format == PixelFormat::kBgra8) has_bgra = true;
    if (m.format == PixelFormat::kGray8) has_gray = true;
  }
  EXPECT_TRUE(has_bgra);
  EXPECT_TRUE(has_gray);

  // UpdateFieldGlbPath fails closed on nonexistent file without mutating state.
  std::string err;
  EXPECT_FALSE(src.UpdateFieldGlbPath("/nonexistent/path/bad.glb", &err));
  EXPECT_FALSE(err.empty());
  EXPECT_TRUE(src.ActiveFieldGlbPath().empty());
  // Passing validate_file=false allows callers that pre-validated off-lock to
  // update path lock-minimally without disk I/O, and empty string reverts cleanly.
  EXPECT_TRUE(
      src.UpdateFieldGlbPath("/prevalidated/field.glb", &err, /*validate_file=*/false));
  EXPECT_EQ(src.ActiveFieldGlbPath(), "/prevalidated/field.glb");
  EXPECT_TRUE(src.UpdateFieldGlbPath("", &err, /*validate_file=*/false));
  EXPECT_TRUE(src.ActiveFieldGlbPath().empty());

  // Verify live BGRA8 frame delivery.
  std::mutex mu;
  std::condition_variable cv;
  Frame captured;
  src.SetFrameCallback([&](const Frame& f) {
    std::lock_guard lock(mu);
    if (!captured.holds_image()) {
      captured = f.Clone();
      cv.notify_all();
    }
  });
  ASSERT_TRUE(src.Start());
  {
    std::unique_lock lock(mu);
    ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5),
                            [&]() { return captured.holds_image(); }));
  }
  src.Stop();

  EXPECT_EQ(captured.format(), PixelFormat::kBgra8);
  EXPECT_EQ(captured.width(), static_cast<uint32_t>(kRenderW));
  EXPECT_EQ(captured.height(), static_cast<uint32_t>(kRenderH));
  EXPECT_EQ(captured.stride(),
            static_cast<uint32_t>(kRenderW * kBgraBytesPerPixel));
  EXPECT_EQ(captured.size(),
            static_cast<size_t>(kRenderW) * kRenderH * kBgraBytesPerPixel);

  // Verify SetMode accepts both Gray8 and BGRA8 and rejects unsupported YUYV.
  EXPECT_TRUE(src.SetMode({640, 480, 30.0, PixelFormat::kGray8}));
  EXPECT_EQ(src.NegotiatedMode().format, PixelFormat::kGray8);
  EXPECT_TRUE(src.SetMode({640, 480, 30.0, PixelFormat::kBgra8}));
  EXPECT_EQ(src.NegotiatedMode().format, PixelFormat::kBgra8);
  EXPECT_FALSE(src.SetMode({640, 480, 30.0, PixelFormat::kYuyv}));
}

TEST(MetalFieldRendererTest,
     SyntheticCameraSourceSustainsRequested60FpsWithoutTimerDriftAndResetsAfterPause) {
  SyntheticCameraSource::Options opts;
  opts.source.camera_id = 11;
  opts.source.name = "sim_pacing_cam";
  opts.source.width = 320;
  opts.source.height = 240;
  opts.source.fps = 60.0;
  opts.source.format = PixelFormat::kGray8;
  opts.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      260.0, 260.0, 160.0, 120.0, 320, 240);
  opts.layout = MakeDefaultDemoFieldLayout();
  opts.rasterize = false;  // Isolate pacing accuracy from rasterization cost.

  SyntheticCameraSource src(opts);
  std::mutex mu;
  std::condition_variable cv;
  std::vector<int64_t> stamp_ns;
  constexpr size_t kWarmupFrames = 6u;
  constexpr size_t kTargetFrames = 42u;
  size_t notify_at = kTargetFrames;
  src.SetFrameCallback([&](const Frame& f) {
    std::lock_guard lock(mu);
    stamp_ns.push_back(f.capture_time_ns());
    if (stamp_ns.size() >= notify_at) cv.notify_all();
  });

  ASSERT_TRUE(src.Start());
  {
    std::unique_lock lock(mu);
    ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(3),
                            [&]() { return stamp_ns.size() >= kTargetFrames; }));
  }

  double measured_fps = 0.0;
  {
    std::lock_guard lock(mu);
    ASSERT_GE(stamp_ns.size(), kTargetFrames);
    const int64_t dt_ns = stamp_ns[kTargetFrames - 1u] - stamp_ns[kWarmupFrames];
    ASSERT_GT(dt_ns, 0);
    measured_fps = static_cast<double>((kTargetFrames - 1u) - kWarmupFrames) /
                   (static_cast<double>(dt_ns) * 1e-9);
  }
  // Drift-free monotonic deadline pacing must sustain ~60.0 fps (without
  // macOS wait_for timer-coalescing drift down to ~54-55 fps).
  EXPECT_GE(measured_fps, 58.2)
      << "SyntheticCameraSource drifted below 60 fps target: " << measured_fps;
  EXPECT_LE(measured_fps, 62.0)
      << "SyntheticCameraSource exceeded 60 fps target: " << measured_fps;

  // Freeze frames for 120 ms, then resume and verify no catch-up burst occurs.
  SyntheticFaultInjection freeze;
  freeze.freeze_frames = true;
  src.SetFaultInjection(freeze);
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  constexpr size_t kResumeFrames = 12u;
  {
    std::lock_guard lock(mu);
    stamp_ns.clear();
    notify_at = kResumeFrames;
  }
  src.ClearFaultInjection();
  double resume_span_ms = 0.0;
  {
    std::unique_lock lock(mu);
    ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(2),
                            [&]() { return stamp_ns.size() >= kResumeFrames; }));
    resume_span_ms =
        static_cast<double>(stamp_ns[kResumeFrames - 1u] - stamp_ns[0]) * 1e-6;
  }

  // After resume, 11 frame intervals at 60 fps must take at least ~140 ms
  // (would be < 20 ms if stale deadlines triggered a catch-up burst).
  EXPECT_GT(resume_span_ms, 140.0)
      << "Unexpected catch-up burst after freeze resume: span=" << resume_span_ms
      << " ms";

  // Verify forced_negotiated_mode with a distinct FPS (30 fps vs requested
  // 60 fps) paces cleanly at ~30 fps instead of busy-spinning.
  constexpr size_t kForcedWarmupFrames = 3u;
  constexpr size_t kForcedTargetFrames = 15u;
  {
    std::lock_guard lock(mu);
    stamp_ns.clear();
    notify_at = kForcedTargetFrames;
  }
  SyntheticFaultInjection forced_30;
  forced_30.forced_negotiated_mode =
      CameraMode{320, 240, 30.0, PixelFormat::kGray8};
  src.SetFaultInjection(forced_30);
  double forced_fps = 0.0;
  {
    std::unique_lock lock(mu);
    ASSERT_TRUE(cv.wait_for(
        lock, std::chrono::seconds(2),
        [&]() { return stamp_ns.size() >= kForcedTargetFrames; }));
    const int64_t dt_ns =
        stamp_ns[kForcedTargetFrames - 1u] - stamp_ns[kForcedWarmupFrames];
    ASSERT_GT(dt_ns, 0);
    forced_fps =
        static_cast<double>((kForcedTargetFrames - 1u) - kForcedWarmupFrames) /
        (static_cast<double>(dt_ns) * 1e-9);
  }
  src.Stop();

  EXPECT_GE(forced_fps, 28.0)
      << "forced_negotiated_mode 30 fps drifted too low: " << forced_fps;
  EXPECT_LE(forced_fps, 32.5)
      << "forced_negotiated_mode 30 fps spun above target: " << forced_fps;
}

TEST(MetalFieldRendererTest,
     Distorted1280x720CachedRayAprilTagCompositingPreservesSubpixelAccuracy) {
  if (!IsMetalFieldRendererAvailable()) {
    GTEST_SKIP() << "Metal GPU unavailable on this host";
  }

  FieldLayout layout;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &layout, &err))
      << err;

  constexpr int kW = 1280;
  constexpr int kH = 720;
  const auto cam = gpu_apriltags::CameraModel::make_brown_conrady(
      680.0, 680.0, 640.0, 360.0, kW, kH, -0.06, 0.015, 0.0002, -0.0001);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.26, -0.22, 0.48, -8.0, -12.0, 0.0);
  const auto T_field_robot = MakeFieldRobotPose(-6.22, -0.06, 0.0, 0.0);

  MetalFieldRenderer renderer;
  renderer.SetFieldLayout(layout);
  SyntheticRenderOptions ropts;
  ropts.render_3d_field = true;
  std::vector<uint8_t> bgra;
  const auto rendered_tags =
      renderer.RenderFrame(layout, cam, ext, T_field_robot, ropts, bgra);
  ASSERT_GE(rendered_tags.size(), 2u);

  PipelineConfig pcfg;
  pcfg.camera_model = cam;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  pcfg.detector.backend = "cpu";
  VisionPipeline pipeline(pcfg);

  FrameMetadata meta;
  meta.width = kW;
  meta.height = kH;
  meta.stride = kW * kBgraBytesPerPixel;
  meta.format = PixelFormat::kBgra8;
  meta.capture_time_ns = kTestBaseNs;
  meta.sequence_number = 1;
  const FrameResult res = pipeline.ProcessFrame(Frame::Owned(meta, bgra));

  EXPECT_GE(res.tags.size(), 2u);
  ASSERT_TRUE(res.pose.valid);
  EXPECT_LT(res.pose.reproj_rms_px, 0.40);
  EXPECT_NEAR(res.pose.pose_2d.x_m, -6.22, 0.03);
  EXPECT_NEAR(res.pose.pose_2d.y_m, -0.06, 0.03);
  EXPECT_NEAR(res.pose.pose_2d.yaw_rad, 0.0, 0.02);
}

TEST(MetalFieldRendererTest,
     FrustumCullingSkipsOffScreenInstancesAndPreservesVisibleRender) {
  if (!IsMetalFieldRendererAvailable()) {
    GTEST_SKIP() << "Metal GPU unavailable on this host";
  }

  // Build a multi-instance Z-up GLB with a 1x1 m quad mesh placed at 3 poses:
  //   - Instance 0: directly in front of camera at x = 0.0, y = 0.0, z in [0, 1]
  //   - Instance 1: far behind the camera at x = -18.0, y = 0.0
  //   - Instance 2: far off to the left outside FOV at x = 0.0, y = +18.0
  auto make_multi_instance_glb =
      [](const std::vector<std::array<double, 3>>& translations) {
        std::vector<uint8_t> bin;
        const std::array<std::array<float, 3>, 4> quad = {{
            {0.0f, -0.5f, 0.0f},
            {0.0f, 0.5f, 0.0f},
            {0.0f, 0.5f, 1.0f},
            {0.0f, -0.5f, 1.0f},
        }};
        for (const auto& v : quad) {
          AppendLeF32(bin, v[0]);
          AppendLeF32(bin, v[1]);
          AppendLeF32(bin, v[2]);
        }
        const size_t idx_off = bin.size();
        for (uint16_t i : std::array<uint16_t, 6>{0, 1, 2, 0, 2, 3}) {
          AppendLeU16(bin, i);
        }
        nlohmann::json nodes = nlohmann::json::array();
        nlohmann::json root_ids = nlohmann::json::array();
        for (size_t i = 0; i < translations.size(); ++i) {
          nodes.push_back({{"mesh", 0}, {"translation", translations[i]}});
          root_ids.push_back(static_cast<int>(i));
        }
        const nlohmann::json doc = {
            {"asset", {{"version", "2.0"}, {"extras", {{"z_up", true}}}}},
            {"scene", 0},
            {"scenes", {{{"nodes", root_ids}}}},
            {"nodes", nodes},
            {"materials",
             {{{"name", "panel"},
               {"pbrMetallicRoughness",
                {{"baseColorFactor", {0.25, 0.65, 0.30, 1.0}},
                 {"metallicFactor", 0.1},
                 {"roughnessFactor", 0.5}}}}}},
            {"meshes",
             {{{"primitives",
                {{{"attributes", {{"POSITION", 0}}},
                  {"indices", 1},
                  {"material", 0},
                  {"mode", 4}}}}}}},
            {"buffers", {{{"byteLength", bin.size()}}}},
            {"bufferViews",
             {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}},
              {{"buffer", 0}, {"byteOffset", idx_off}, {"byteLength", 12}}}},
            {"accessors",
             {{{"bufferView", 0},
               {"componentType", 5126},
               {"count", 4},
               {"type", "VEC3"}},
              {{"bufferView", 1},
               {"componentType", 5123},
               {"count", 6},
               {"type", "SCALAR"}}}},
        };
        return PackGlb(doc, std::move(bin));
      };

  // Symmetric pair of off-screen instances around x=0, y=0 keeps aligned center
  // identical between the 5-instance GLB and the 1-instance reference GLB!
  const auto glb_5inst = make_multi_instance_glb({
      {0.0, 0.0, 0.0},      // Visible directly in front of camera
      {-15.0, 0.0, 0.0},    // Far behind camera (culled)
      {15.0, 28.0, 0.0},    // Far outside left FOV (even with overscan, culled)
      {15.0, -28.0, 0.0},   // Far outside right FOV (even with overscan, culled)
      {-15.0, -28.0, 0.0},  // Far behind-right (culled)
  });
  const auto glb_1inst = make_multi_instance_glb({
      {0.0, 0.0, 0.0},
  });

  const std::filesystem::path p5 =
      std::filesystem::path(testing::TempDir()) / "theia_frustum_5inst.glb";
  const std::filesystem::path p1 =
      std::filesystem::path(testing::TempDir()) / "theia_frustum_1inst.glb";
  {
    std::ofstream f5(p5, std::ios::binary);
    f5.write(reinterpret_cast<const char*>(glb_5inst.data()),
             static_cast<std::streamsize>(glb_5inst.size()));
    std::ofstream f1(p1, std::ios::binary);
    f1.write(reinterpret_cast<const char*>(glb_1inst.data()),
             static_cast<std::streamsize>(glb_1inst.size()));
  }

  FieldLayout layout = MakeDefaultDemoFieldLayout();
  layout.tags.clear();  // Pure 3D geometry comparison without AprilTag overlay.

  MetalFieldRenderer r_multi;
  MetalFieldRenderer r_ref;
  r_multi.SetFieldLayout(layout);
  r_ref.SetFieldLayout(layout);
  std::string err;
  ASSERT_TRUE(r_multi.LoadGlbFile(p5, &err)) << err;
  ASSERT_TRUE(r_ref.LoadGlbFile(p1, &err)) << err;

  // Test both pinhole and Brown-Conrady distorted (overscan) camera models.
  const double cx = 0.5 * (layout.min_x_m() + layout.max_x_m());
  const double cy = 0.5 * (layout.min_y_m() + layout.max_y_m());
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.5, 0.0, 0.0, 0.0);
  // Camera at (cx - 2.0, cy) facing +X toward the visible panel at (cx, cy).
  const auto T_robot = MakeFieldRobotPose(cx - 2.0, cy, 0.0, 0.0);
  SyntheticRenderOptions ropts;
  ropts.render_3d_field = true;

  const std::array<gpu_apriltags::CameraModel, 2> cameras = {{
      gpu_apriltags::CameraModel::make_pinhole(520.0, 520.0, 320.0, 240.0,
                                               kRenderW, kRenderH),
      gpu_apriltags::CameraModel::make_brown_conrady(
          520.0, 520.0, 320.0, 240.0, kRenderW, kRenderH, -0.08, 0.02, 0.0,
          0.0),
  }};
  for (const auto& cam : cameras) {
    std::vector<uint8_t> bgra_multi, bgra_ref;
    std::vector<float> depth_multi, depth_ref;
    (void)r_multi.RenderFrame(layout, cam, ext, T_robot, ropts, bgra_multi,
                              &depth_multi);
    (void)r_ref.RenderFrame(layout, cam, ext, T_robot, ropts, bgra_ref,
                            &depth_ref);

    const MetalRenderStats stats = r_multi.LastRenderStats();
    EXPECT_EQ(stats.total_instances, 5u);
    EXPECT_EQ(stats.visible_instances, 1u);
    EXPECT_EQ(stats.visible_submeshes, 1u);
    EXPECT_EQ(bgra_multi, bgra_ref);
    ASSERT_EQ(depth_multi.size(), depth_ref.size());
    for (size_t i = 0; i < depth_multi.size(); ++i) {
      EXPECT_NEAR(depth_multi[i], depth_ref[i], 1e-4f);
    }
  }

  // Turn camera 180 deg away (facing -X): only the 1 instance directly behind
  // (+X becomes -X -> instance at -15, 0) is in front, still culling the rest;
  // pitch straight up (+85 deg) to cull all 5 instances cleanly (0 draw calls)!
  const auto ext_up =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 5.0, 0.0, -85.0, 0.0);
  std::vector<uint8_t> sky_bgra;
  std::vector<float> sky_depth;
  (void)r_multi.RenderFrame(layout, cameras[0], ext_up, T_robot, ropts,
                            sky_bgra, &sky_depth);
  EXPECT_EQ(r_multi.LastRenderStats().visible_instances, 0u);
  EXPECT_EQ(r_multi.LastRenderStats().visible_submeshes, 0u);

  std::error_code ec;
  std::filesystem::remove(p5, ec);
  std::filesystem::remove(p1, ec);
}

TEST(MetalFieldRendererTest,
     SharedGpuCacheServesMultipleConcurrentRenderersIdenticallyAndTsanClean) {
  if (!IsMetalFieldRendererAvailable()) {
    GTEST_SKIP() << "Metal GPU unavailable on this host";
  }

  const auto glb_bytes = MakeQuadGlb(
      {{{0.0f, -1.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 1.0f, 2.0f},
        {0.0f, -1.0f, 2.0f}}},
      {0.0, 0.0, 0.0}, /*mark_z_up=*/true);
  const std::filesystem::path tmp_glb =
      std::filesystem::path(testing::TempDir()) / "theia_shared_cache_test.glb";
  {
    std::ofstream f(tmp_glb, std::ios::binary);
    f.write(reinterpret_cast<const char*>(glb_bytes.data()),
            static_cast<std::streamsize>(glb_bytes.size()));
  }

  FieldLayout layout = MakeDefaultDemoFieldLayout();
  layout.tags.clear();
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 240.0, kRenderW, kRenderH);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.6, 0.0, 0.0, 0.0);
  const double cx = 0.5 * (layout.min_x_m() + layout.max_x_m());
  const double cy = 0.5 * (layout.min_y_m() + layout.max_y_m());
  const auto T_robot = MakeFieldRobotPose(cx - 2.5, cy, 0.0, 0.0);
  SyntheticRenderOptions ropts;
  ropts.render_3d_field = true;

  // Launch 4 MetalFieldRenderers concurrently loading the exact same .glb and
  // rendering frames in parallel (exercises singleflight + weak_ptr cache +
  // multi-queue shared MTLBuffer read safety under TSan!).
  constexpr int kNumRenderers = 4;
  std::vector<std::vector<uint8_t>> outputs(kNumRenderers);
  std::vector<std::vector<float>> depths(kNumRenderers);
  std::vector<uint8_t> load_ok(kNumRenderers, 0u);
  std::vector<uint8_t> cache_hits(kNumRenderers, 0u);
  std::vector<std::thread> threads;
  threads.reserve(kNumRenderers);

  for (int i = 0; i < kNumRenderers; ++i) {
    threads.emplace_back([&, i]() {
      MetalFieldRenderer renderer;
      renderer.SetFieldLayout(layout);
      std::string err;
      load_ok[i] = renderer.LoadGlbFile(tmp_glb, &err) ? 1u : 0u;
      if (load_ok[i] == 0u) return;
      cache_hits[i] =
          renderer.LastRenderStats().last_load_cache_hit ? 1u : 0u;
      for (int f = 0; f < 3; ++f) {
        (void)renderer.RenderFrame(layout, cam, ext, T_robot, ropts, outputs[i],
                                   &depths[i]);
      }
    });
  }
  for (auto& t : threads) t.join();

  int hit_count = 0;
  for (int i = 0; i < kNumRenderers; ++i) {
    ASSERT_NE(load_ok[i], 0u);
    if (cache_hits[i] != 0u) ++hit_count;
    EXPECT_EQ(outputs[i], outputs[0]);
    EXPECT_EQ(depths[i], depths[0]);
  }
  // At least 3 of 4 concurrent/sequential loads must coalesce or hit cache
  // (at most 1 cold leader parses & uploads!).
  EXPECT_GE(hit_count, kNumRenderers - 1);

  // Sequential warm hit check while a holder keeps the shared scene alive, then
  // verify weak_ptr release when all holders drop.
  {
    MetalFieldRenderer holder;
    holder.SetFieldLayout(layout);
    std::string err;
    ASSERT_TRUE(holder.LoadGlbFile(tmp_glb, &err)) << err;
    EXPECT_FALSE(holder.LastRenderStats().last_load_cache_hit)
        << "All previous renderers were destroyed, so weak_ptr cache entry "
           "should have released cleanly";

    MetalFieldRenderer second;
    second.SetFieldLayout(layout);
    ASSERT_TRUE(second.LoadGlbFile(tmp_glb, &err)) << err;
    EXPECT_TRUE(second.LastRenderStats().last_load_cache_hit)
        << "Second live renderer must hit process-wide shared GPU scene cache";
  }

  std::error_code ec;
  std::filesystem::remove(tmp_glb, ec);
}

// ============================================================================
// 3. Env-Gated Real CoreML DepthAnythingV2 + Metal PBR + SLAM Evaluation
// ============================================================================

TEST(MetalFieldRendererTest,
     RealDepthAnythingV2CorrelatesWithMetalGroundTruthDepth) {
  const char* model_env = std::getenv("THEIA_REAL_DEPTH_MODEL_PATH");
  if (!model_env || model_env[0] == '\0') {
    GTEST_SKIP() << "Set THEIA_REAL_DEPTH_MODEL_PATH to run real CoreML depth "
                    "evaluation on Metal PBR 3D field renders";
  }
  if (!IsMetalFieldRendererAvailable()) {
    GTEST_SKIP() << "Metal unavailable";
  }

  FieldLayout layout;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &layout, &err))
      << err;

  MetalFieldRenderer renderer;
  ASSERT_TRUE(renderer.IsAvailable());
  renderer.SetFieldLayout(layout);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 240.0, kRenderW, kRenderH);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -10.0, 0.0);
  const auto T_field_robot = MakeFieldRobotPose(-6.20, -0.05, 0.0, 0.0);

  SyntheticRenderOptions ropts;
  ropts.render_3d_field = true;
  std::vector<uint8_t> bgra;
  std::vector<float> gt_depth_m;
  const auto rendered_tags = renderer.RenderFrame(
      layout, cam, ext, T_field_robot, ropts, bgra, &gt_depth_m);
  ASSERT_FALSE(rendered_tags.empty());

  PipelineConfig pcfg;
  pcfg.camera_model = cam;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  pcfg.detector.backend = "cpu";
  pcfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "tags",
          .kind = "apriltag",
          .enabled = true,
          .execution_mode = "sync",
      },
      PipelineStageSpec{
          .id = "depth",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "coreml"},
                     {"model_path", std::string(model_env)},
                     {"compute_units", "all"},
                     {"output_format", "inverse_depth"}},
      },
  };
  VisionPipeline pipeline(pcfg);

  FrameMetadata meta;
  meta.width = kRenderW;
  meta.height = kRenderH;
  meta.stride = kRenderW * kBgraBytesPerPixel;
  meta.format = PixelFormat::kBgra8;
  meta.capture_time_ns = kTestBaseNs;
  meta.sequence_number = 1;
  const Frame frame = Frame::Owned(meta, bgra);
  const FrameResult res = pipeline.ProcessFrame(frame);

  ASSERT_TRUE(res.depth.has_value());
  ASSERT_TRUE(res.depth->valid);
  ASSERT_NE(res.depth->values, nullptr);
  ASSERT_FALSE(res.tags.empty());

  // Compute Pearson correlation between predicted inverse-depth and ground-truth 1/Z.
  const uint32_t dw = res.depth->width;
  const uint32_t dh = res.depth->height;
  std::vector<double> pred_inv;
  std::vector<double> gt_inv;
  pred_inv.reserve(2000u);
  gt_inv.reserve(2000u);
  for (uint32_t gy = 4; gy + 4 < dh; gy += 8) {
    const int py = std::clamp(
        static_cast<int>(((gy + 0.5) * kRenderH) / dh), 0, kRenderH - 1);
    for (uint32_t gx = 4; gx + 4 < dw; gx += 8) {
      const int px = std::clamp(
          static_cast<int>(((gx + 0.5) * kRenderW) / dw), 0, kRenderW - 1);
      const float gz = gt_depth_m[static_cast<size_t>(py) * kRenderW + px];
      const float pd = (*res.depth->values)[static_cast<size_t>(gy) * dw + gx];
      if (std::isfinite(gz) && gz > 0.4f && gz < 20.0f && std::isfinite(pd)) {
        gt_inv.push_back(1.0 / static_cast<double>(gz));
        pred_inv.push_back(static_cast<double>(pd));
      }
    }
  }
  ASSERT_GT(pred_inv.size(), 100u);
  double mean_p = 0.0;
  double mean_g = 0.0;
  for (size_t i = 0; i < pred_inv.size(); ++i) {
    mean_p += pred_inv[i];
    mean_g += gt_inv[i];
  }
  mean_p /= static_cast<double>(pred_inv.size());
  mean_g /= static_cast<double>(gt_inv.size());
  double cov = 0.0;
  double var_p = 0.0;
  double var_g = 0.0;
  for (size_t i = 0; i < pred_inv.size(); ++i) {
    const double dp = pred_inv[i] - mean_p;
    const double dg = gt_inv[i] - mean_g;
    cov += dp * dg;
    var_p += dp * dp;
    var_g += dg * dg;
  }
  const double pearson_r = cov / std::sqrt(std::max(1e-12, var_p * var_g));
  std::fprintf(stderr,
               "[Metal+DepthAnythingV2] samples=%zu pearson_r(inv_depth vs 1/Z)=%.4f "
               "infer_us=%.0f tags=%zu\n",
               pred_inv.size(), pearson_r, res.depth->infer_time_us,
               res.tags.size());
  EXPECT_GT(pearson_r, 0.65);

  // Feed into SlamMapper and verify AprilTag metric scale calibration + 2D/3D output!
  SlamMapper slam;
  slam.SetFieldLayout(layout);
  SlamDepthInput slam_in;
  slam_in.camera_key = "front-left";
  slam_in.depth = *res.depth;
  slam_in.color_frame = &frame;
  slam_in.camera_model = cam;
  slam_in.calibrated = true;
  slam_in.extrinsics = ext;
  slam_in.tags = res.tags;
  slam_in.robot_pose_field = Pose3d::FromSE3(T_field_robot);
  slam_in.now_ns = kTestBaseNs;
  slam.IntegrateDepth(slam_in);

  const SlamSummary sum = slam.GetSummary(kTestBaseNs);
  std::fprintf(stderr,
               "[Metal+DepthAnythingV2+SLAM] mode=%s scale=%s(a=%.4f, b=%.4f) "
               "voxels=%u occ=%u\n",
               sum.frame_mode.c_str(), sum.scale_method.c_str(),
               sum.scale_factor, sum.scale_shift, sum.voxel_count,
               sum.occupied_cells);
  EXPECT_EQ(sum.frame_mode, "field");
  EXPECT_TRUE(sum.scale_method == "apriltag" ||
              sum.scale_method == "apriltag_floor")
      << "unexpected scale_method=" << sum.scale_method;
  EXPECT_GT(sum.voxel_count, 50u);
  EXPECT_GT(sum.occupied_cells, 5u);
}

TEST(MetalFieldRendererTest,
     RealFieldGlbCadRendersWithAprilTagsAndDepthAnythingV2) {
  const char* glb_env = std::getenv("THEIA_REAL_FIELD_GLB_PATH");
  if (!glb_env || glb_env[0] == '\0') {
    GTEST_SKIP() << "Set THEIA_REAL_FIELD_GLB_PATH to evaluate a real .glb CAD";
  }
  if (!IsMetalFieldRendererAvailable()) {
    GTEST_SKIP() << "Metal unavailable";
  }

  FieldLayout layout;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-andymark.json",
                                      kFrcAprilTagSizeM, &layout, &err))
      << err;

  const auto t0 = steady_now_ns();
  GlbLoadOptions load_opts;
  load_opts.align_layout = &layout;
  load_opts.align_to_field_bounds = true;
  FieldSceneMesh parsed;
  ASSERT_TRUE(LoadGlbFromFile(glb_env, load_opts, &parsed, &err)) << err;
  const double parse_ms = static_cast<double>(steady_now_ns() - t0) * 1e-6;
  std::fprintf(
      stderr,
      "[RealGLB] parse=%.1fms unique_verts=%zu unique_indices=%zu submeshes=%zu "
      "instances=%zu instanced_tris=%llu bounds=[%.3f..%.3f, %.3f..%.3f, %.3f..%.3f]\n",
      parse_ms, parsed.vertices.size(), parsed.indices.size(),
      parsed.submeshes.size(), parsed.instances.size(),
      static_cast<unsigned long long>(parsed.total_instanced_triangles),
      parsed.bounds_min_m[0], parsed.bounds_max_m[0], parsed.bounds_min_m[1],
      parsed.bounds_max_m[1], parsed.bounds_min_m[2], parsed.bounds_max_m[2]);

  MetalFieldRenderer renderer;
  ASSERT_TRUE(renderer.IsAvailable());
  renderer.SetFieldLayout(layout);
  const auto t_load = steady_now_ns();
  ASSERT_TRUE(renderer.LoadGlbFile(glb_env, &err)) << err;
  const double gpu_load_ms = static_cast<double>(steady_now_ns() - t_load) * 1e-6;

  // Position robot in Red zone facing +X toward the Red Hub (Tags 9 & 10).
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 240.0, kRenderW, kRenderH);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -10.0, 0.0);
  const auto T_field_robot = MakeFieldRobotPose(-6.20, -0.05, 0.0, 0.0);

  SyntheticRenderOptions ropts;
  ropts.render_3d_field = true;
  std::vector<uint8_t> bgra;
  std::vector<float> gt_depth_m;
  // Warm up 5 frames, then time steady-state 1-cam and 4-cam concurrent renders
  // at both 640x480 and 1280x720 (plus verify warm shared GPU cache load time!).
  constexpr int kWarmupFrames = 5;
  constexpr int kBenchFrames = 30;
  for (int w = 0; w < kWarmupFrames; ++w) {
    (void)renderer.RenderFrame(layout, cam, ext, T_field_robot, ropts, bgra,
                               &gt_depth_m);
  }
  std::vector<RenderedTagGroundTruth> rendered_tags;
  const auto t_ren = steady_now_ns();
  for (int f = 0; f < kBenchFrames; ++f) {
    rendered_tags = renderer.RenderFrame(layout, cam, ext, T_field_robot, ropts,
                                         bgra, &gt_depth_m);
  }
  const double render_ms =
      static_cast<double>(steady_now_ns() - t_ren) * 1e-6 / kBenchFrames;
  const MetalRenderStats rstats = renderer.LastRenderStats();

  // Measure 1-cam 1280x720 steady-state render.
  constexpr int kHdW = 1280;
  constexpr int kHdH = 720;
  const auto cam_hd = gpu_apriltags::CameraModel::make_pinhole(
      1040.0, 1040.0, 640.0, 360.0, kHdW, kHdH);
  std::vector<uint8_t> hd_bgra;
  for (int w = 0; w < kWarmupFrames; ++w) {
    (void)renderer.RenderFrame(layout, cam_hd, ext, T_field_robot, ropts,
                               hd_bgra);
  }
  const auto t_hd = steady_now_ns();
  for (int f = 0; f < kBenchFrames; ++f) {
    (void)renderer.RenderFrame(layout, cam_hd, ext, T_field_robot, ropts,
                               hd_bgra);
  }
  const double render_hd_ms =
      static_cast<double>(steady_now_ns() - t_hd) * 1e-6 / kBenchFrames;

  // Measure warm shared-cache load + 4-cam concurrent steady-state FPS
  // (4 distinct cameras facing 4 different directions on the robot).
  constexpr int kNumSimCams = 4;
  const std::array<double, kNumSimCams> cam_yaws_deg = {0.0, 90.0, 180.0, -90.0};
  std::vector<std::unique_ptr<MetalFieldRenderer>> sim_cams;
  sim_cams.reserve(kNumSimCams);
  const auto t_warm_load = steady_now_ns();
  for (int c = 0; c < kNumSimCams; ++c) {
    auto r = std::make_unique<MetalFieldRenderer>();
    r->SetFieldLayout(layout);
    ASSERT_TRUE(r->LoadGlbFile(glb_env, &err)) << err;
    EXPECT_TRUE(r->LastRenderStats().last_load_cache_hit);
    sim_cams.push_back(std::move(r));
  }
  const double warm_4cam_load_ms =
      static_cast<double>(steady_now_ns() - t_warm_load) * 1e-6;

  auto bench_4cam = [&](const gpu_apriltags::CameraModel& bcam) {
    std::vector<std::thread> workers;
    std::vector<std::vector<uint8_t>> bufs(kNumSimCams);
    // Warm up each camera's render targets first.
    for (int c = 0; c < kNumSimCams; ++c) {
      const auto cext = CameraExtrinsics::FromXyzYprDeg(
          0.25, 0.0, 0.48, cam_yaws_deg[c], -10.0, 0.0);
      (void)sim_cams[c]->RenderFrame(layout, bcam, cext, T_field_robot, ropts,
                                     bufs[c]);
    }
    const auto t0_4 = steady_now_ns();
    for (int c = 0; c < kNumSimCams; ++c) {
      workers.emplace_back([&, c]() {
        const auto cext = CameraExtrinsics::FromXyzYprDeg(
            0.25, 0.0, 0.48, cam_yaws_deg[c], -10.0, 0.0);
        for (int f = 0; f < kBenchFrames; ++f) {
          (void)sim_cams[c]->RenderFrame(layout, bcam, cext, T_field_robot,
                                         ropts, bufs[c]);
        }
      });
    }
    for (auto& th : workers) th.join();
    const double wall_s = static_cast<double>(steady_now_ns() - t0_4) * 1e-9;
    return static_cast<double>(kBenchFrames) / std::max(1e-6, wall_s);
  };

  const double fps_4cam_vga = bench_4cam(cam);
  const double fps_4cam_hd = bench_4cam(cam_hd);

  std::fprintf(
      stderr,
      "[RealGLB] cold_gpu_load=%.1fms warm_4cam_cache_load=%.2fms "
      "cull_inst=%llu/%llu cull_sub=%llu/%llu vis_tris=%llu/%llu "
      "1cam_640x480=%.2fms(%.1f FPS) 1cam_1280x720=%.2fms(%.1f FPS) "
      "4cam_640x480=%.1f FPS/cam 4cam_1280x720=%.1f FPS/cam rendered_tags=%zu\n",
      gpu_load_ms, warm_4cam_load_ms,
      static_cast<unsigned long long>(rstats.visible_instances),
      static_cast<unsigned long long>(rstats.total_instances),
      static_cast<unsigned long long>(rstats.visible_submeshes),
      static_cast<unsigned long long>(rstats.total_submeshes),
      static_cast<unsigned long long>(rstats.visible_instanced_triangles),
      static_cast<unsigned long long>(rstats.total_instanced_triangles),
      render_ms, 1000.0 / std::max(1e-3, render_ms),
      render_hd_ms, 1000.0 / std::max(1e-3, render_hd_ms),
      fps_4cam_vga, fps_4cam_hd, rendered_tags.size());
  ASSERT_FALSE(rendered_tags.empty());

  // Optionally dump rendered frame to PPM for visual inspection.
  if (const char* dump_path = std::getenv("THEIA_DUMP_RENDER_PPM_PATH");
      dump_path && dump_path[0] != '\0') {
    std::ofstream ppm(dump_path, std::ios::binary);
    ppm << "P6\n" << kRenderW << " " << kRenderH << "\n255\n";
    for (size_t i = 0; i < static_cast<size_t>(kRenderW) * kRenderH; ++i) {
      const char rgb[3] = {
          static_cast<char>(bgra[i * 4u + 2u]),
          static_cast<char>(bgra[i * 4u + 1u]),
          static_cast<char>(bgra[i * 4u + 0u]),
      };
      ppm.write(rgb, 3);
    }
  }

  // Verify AprilTag detection & accurate robot pose against 2026-rebuilt-andymark.json!
  PipelineConfig pcfg;
  pcfg.camera_model = cam;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  pcfg.detector.backend = "cpu";
  const char* model_env = std::getenv("THEIA_REAL_DEPTH_MODEL_PATH");
  if (model_env && model_env[0] != '\0') {
    pcfg.pipeline_stages = {
        PipelineStageSpec{
            .id = "tags",
            .kind = "apriltag",
            .enabled = true,
            .execution_mode = "sync",
        },
        PipelineStageSpec{
            .id = "depth",
            .kind = "ml_depth",
            .enabled = true,
            .execution_mode = "sync",
            .config = {{"runtime", "coreml"},
                       {"model_path", std::string(model_env)},
                       {"compute_units", "all"},
                       {"output_format", "inverse_depth"}},
        },
    };
  }
  VisionPipeline pipeline(pcfg);
  FrameMetadata meta;
  meta.width = kRenderW;
  meta.height = kRenderH;
  meta.stride = kRenderW * kBgraBytesPerPixel;
  meta.format = PixelFormat::kBgra8;
  meta.capture_time_ns = kTestBaseNs;
  meta.sequence_number = 1;
  const Frame frame = Frame::Owned(meta, bgra);
  const FrameResult res = pipeline.ProcessFrame(frame);

  EXPECT_GE(res.tags.size(), 1u);
  ASSERT_TRUE(res.pose.valid);
  EXPECT_NEAR(res.pose.pose_2d.x_m, -6.20, 0.05);
  EXPECT_NEAR(res.pose.pose_2d.y_m, -0.05, 0.05);
  EXPECT_NEAR(res.pose.pose_2d.yaw_rad, 0.0, 0.03);
  std::fprintf(stderr,
               "[RealGLB+Tags] detected=%zu pose=(%.3f, %.3f, %.3f rad) rms=%.3f px\n",
               res.tags.size(), res.pose.pose_2d.x_m, res.pose.pose_2d.y_m,
               res.pose.pose_2d.yaw_rad, res.pose.reproj_rms_px);

  if (model_env && model_env[0] != '\0') {
    ASSERT_TRUE(res.depth.has_value());
    ASSERT_TRUE(res.depth->valid);
    ASSERT_NE(res.depth->values, nullptr);
    const uint32_t dw = res.depth->width;
    const uint32_t dh = res.depth->height;
    std::vector<double> pred_inv;
    std::vector<double> gt_inv;
    for (uint32_t gy = 4; gy + 4 < dh; gy += 8) {
      const int py = std::clamp(
          static_cast<int>(((gy + 0.5) * kRenderH) / dh), 0, kRenderH - 1);
      for (uint32_t gx = 4; gx + 4 < dw; gx += 8) {
        const int px = std::clamp(
            static_cast<int>(((gx + 0.5) * kRenderW) / dw), 0, kRenderW - 1);
        const float gz = gt_depth_m[static_cast<size_t>(py) * kRenderW + px];
        const float pd = (*res.depth->values)[static_cast<size_t>(gy) * dw + gx];
        if (std::isfinite(gz) && gz > 0.4f && gz < 20.0f && std::isfinite(pd)) {
          gt_inv.push_back(1.0 / static_cast<double>(gz));
          pred_inv.push_back(static_cast<double>(pd));
        }
      }
    }
    ASSERT_GT(pred_inv.size(), 100u);
    double mean_p = 0.0, mean_g = 0.0;
    for (size_t i = 0; i < pred_inv.size(); ++i) {
      mean_p += pred_inv[i];
      mean_g += gt_inv[i];
    }
    mean_p /= static_cast<double>(pred_inv.size());
    mean_g /= static_cast<double>(pred_inv.size());
    double cov = 0.0, var_p = 0.0, var_g = 0.0;
    for (size_t i = 0; i < pred_inv.size(); ++i) {
      const double dp = pred_inv[i] - mean_p;
      const double dg = gt_inv[i] - mean_g;
      cov += dp * dg;
      var_p += dp * dp;
      var_g += dg * dg;
    }
    const double pearson_r = cov / std::sqrt(std::max(1e-12, var_p * var_g));
    std::fprintf(stderr,
                 "[RealGLB+DepthAnythingV2] samples=%zu pearson_r=%.4f infer_us=%.0f\n",
                 pred_inv.size(), pearson_r, res.depth->infer_time_us);
    EXPECT_GT(pearson_r, 0.65);

    SlamMapper slam;
    slam.SetFieldLayout(layout);
    SlamDepthInput slam_in;
    slam_in.camera_key = "front-left";
    slam_in.depth = *res.depth;
    slam_in.color_frame = &frame;
    slam_in.camera_model = cam;
    slam_in.calibrated = true;
    slam_in.extrinsics = ext;
    slam_in.tags = res.tags;
    slam_in.robot_pose_field = Pose3d::FromSE3(T_field_robot);
    slam_in.now_ns = kTestBaseNs;
    slam.IntegrateDepth(slam_in);
    const SlamSummary sum = slam.GetSummary(kTestBaseNs);
    const auto cloud_bin = slam.EncodeCloudBinary(kTestBaseNs);
    const uint32_t pt_count =
        static_cast<uint32_t>(cloud_bin[kSlamCloudOffsetPointCount]) |
        (static_cast<uint32_t>(cloud_bin[kSlamCloudOffsetPointCount + 1]) << 8) |
        (static_cast<uint32_t>(cloud_bin[kSlamCloudOffsetPointCount + 2]) << 16) |
        (static_cast<uint32_t>(cloud_bin[kSlamCloudOffsetPointCount + 3]) << 24);
    double floor_z_sq = 0.0;
    size_t floor_n = 0;
    float min_z = 1e9f;
    float max_z = -1e9f;
    for (uint32_t i = 0; i < pt_count; ++i) {
      const size_t base = kSlamCloudHeaderBytes + i * kSlamCloudPointBytes;
      float pz = 0.0f;
      std::memcpy(&pz, cloud_bin.data() + base + kSlamPointOffsetZM, sizeof(pz));
      min_z = std::min(min_z, pz);
      max_z = std::max(max_z, pz);
      if (pz < 0.15f) {
        floor_z_sq += static_cast<double>(pz) * pz;
        ++floor_n;
      }
    }
    const double floor_rms_m =
        (floor_n > 0) ? std::sqrt(floor_z_sq / static_cast<double>(floor_n)) : 0.0;
    std::fprintf(stderr,
                 "[RealGLB+SLAM] mode=%s scale=%s(a=%.4f, b=%.4f) voxels=%u occ=%u "
                 "z=[%.2f..%.2f] floor_n=%zu floor_z_rms=%.3fm\n",
                 sum.frame_mode.c_str(), sum.scale_method.c_str(),
                 sum.scale_factor, sum.scale_shift, sum.voxel_count,
                 sum.occupied_cells, min_z, max_z, floor_n, floor_rms_m);
    EXPECT_EQ(sum.frame_mode, "field");
    EXPECT_EQ(sum.scale_method, "apriltag_floor");
    EXPECT_GT(sum.voxel_count, 50u);
    EXPECT_GT(sum.occupied_cells, 5u);
    EXPECT_GE(min_z, -0.06f);
    EXPECT_LE(max_z, 2.35f);
  }
}

}  // namespace
}  // namespace vision
