#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "core/field_layout.hpp"

namespace vision {

// glTF 2.0 Binary (.glb) wire format constants (little-endian).
inline constexpr uint32_t kGlbMagic = 0x46546C67u;       // "glTF"
inline constexpr uint32_t kGlbVersion2 = 2u;
inline constexpr uint32_t kGlbChunkTypeJson = 0x4E4F534Au;  // "JSON"
inline constexpr uint32_t kGlbChunkTypeBin = 0x004E4942u;   // "BIN\0"
inline constexpr size_t kGlbHeaderBytes = 12u;
inline constexpr size_t kGlbChunkHeaderBytes = 8u;
// Maximum accepted .glb upload/file size (128 MiB).
inline constexpr size_t kMaxGlbFileBytes = 128u * 1024u * 1024u;

static_assert(kGlbHeaderBytes == 3u * sizeof(uint32_t));
static_assert(kGlbChunkHeaderBytes == 2u * sizeof(uint32_t));

// Procedural material surface tags recognized by MetalFieldRenderer's PBR shader.
inline constexpr uint32_t kFieldProceduralSurfaceNone = 0u;
inline constexpr uint32_t kFieldProceduralSurfaceCarpet = 1u;
inline constexpr uint32_t kFieldProceduralSurfaceConcrete = 2u;
inline constexpr uint32_t kFieldProceduralSurfaceMetalPanel = 3u;

// Packed GPU-ready PBR vertex in local or WPILib NWU coordinates.
struct FieldVertex3D {
  std::array<float, 3> position_m{};
  std::array<float, 3> normal{};
  std::array<float, 2> uv{};
  std::array<float, 4> color{1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(FieldVertex3D) == 48u);

// Column-major per-instance model & normal transforms (WPILib NWU meters).
struct FieldInstance3D {
  std::array<float, 16> model_matrix{
      1.0f, 0.0f, 0.0f, 0.0f,  //
      0.0f, 1.0f, 0.0f, 0.0f,  //
      0.0f, 0.0f, 1.0f, 0.0f,  //
      0.0f, 0.0f, 0.0f, 1.0f,
  };
  std::array<float, 16> normal_matrix{
      1.0f, 0.0f, 0.0f, 0.0f,  //
      0.0f, 1.0f, 0.0f, 0.0f,  //
      0.0f, 0.0f, 1.0f, 0.0f,  //
      0.0f, 0.0f, 0.0f, 1.0f,
  };
};
static_assert(sizeof(FieldInstance3D) == 128u);

struct FieldTextureImage {
  std::string mime_type;
  std::vector<uint8_t> encoded_bytes;
};

struct FieldMaterial3D {
  std::string name;
  std::array<float, 4> base_color{0.75f, 0.75f, 0.78f, 1.0f};
  float metallic{0.05f};
  float roughness{0.75f};
  std::array<float, 3> emissive{0.0f, 0.0f, 0.0f};
  // Index into FieldSceneMesh::textures, or -1 if untextured.
  int32_t base_color_texture_index{-1};
  bool alpha_blend{false};
  bool double_sided{false};
  uint32_t procedural_kind{kFieldProceduralSurfaceNone};
};

struct FieldSubmesh3D {
  uint32_t first_index{0};
  uint32_t index_count{0};
  uint32_t material_index{0};
  uint32_t first_instance{0};
  uint32_t instance_count{1};
};

struct FieldSceneMesh {
  std::vector<FieldVertex3D> vertices;
  std::vector<uint32_t> indices;
  std::vector<FieldMaterial3D> materials;
  std::vector<FieldTextureImage> textures;
  std::vector<FieldSubmesh3D> submeshes;
  std::vector<FieldInstance3D> instances;
  uint64_t total_instanced_triangles{0};
  std::array<float, 3> bounds_min_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bounds_max_m{0.0f, 0.0f, 0.0f};
  bool is_procedural{false};
};

struct GlbLoadOptions {
  // Optional FieldLayout used to center XY bounds and ground floor Z=0.
  const FieldLayout* align_layout{nullptr};
  // Keep native Z-up coordinates instead of converting glTF Y-up -> WPILib NWU Z-up.
  // Also auto-detected when GLB asset.extras sets "z_up": true or "upAxis": "Z".
  bool preserve_z_up{false};
  // When true and align_layout != nullptr, aligns mesh XY center and min Z = 0
  // to the layout's origin convention (field_center vs blue_wall).
  bool align_to_field_bounds{true};
};

// Parses a glTF 2.0 binary (.glb) buffer in memory. Fails closed on corrupt,
// truncated, out-of-bounds, non-finite, or unsupported data.
bool LoadGlbFromBytes(std::span<const uint8_t> bytes,
                      const GlbLoadOptions& options, FieldSceneMesh* out,
                      std::string* error = nullptr);

// Loads and parses a glTF 2.0 binary (.glb) file from disk.
bool LoadGlbFromFile(const std::filesystem::path& path,
                     const GlbLoadOptions& options, FieldSceneMesh* out,
                     std::string* error = nullptr);

// Builds a rich, multi-material 3D PBR FRC field scene matching `layout`'s
// dimensions, origin convention, and interior AprilTag structures (Hubs,
// Trench arches, mounting stands, game pieces, alliance walls, guardrails,
// arena backdrop, and overhead stadium lights).
FieldSceneMesh BuildProceduralFieldSceneMesh(const FieldLayout& layout);

}  // namespace vision
