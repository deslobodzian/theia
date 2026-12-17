#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "core/field_layout.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {

// Sentinel depth written into depth_m_out for sky/unhit pixels (meters).
inline constexpr float kMetalFieldFarDepthM = 1000.0f;

// Per-frame frustum-culling and shared GPU cache diagnostics.
struct MetalRenderStats {
  uint64_t total_instances{0};
  uint64_t visible_instances{0};
  uint64_t total_submeshes{0};
  uint64_t visible_submeshes{0};
  uint64_t total_instanced_triangles{0};
  uint64_t visible_instanced_triangles{0};
  bool last_load_cache_hit{false};
};

// Returns true when native Apple Silicon Metal PBR 3D rendering is available.
bool IsMetalFieldRendererAvailable() noexcept;

// Thread-safe offscreen Apple Silicon Metal PBR 3D field renderer for synthetic
// demo/sim cameras. Renders full-resolution lit BGRA8 frames with exact
// CameraModel projection (+ lens distortion warp when distorted), composites
// depth-occluded sub-pixel AprilTags from FieldLayout, and optionally outputs
// ground-truth optical Z depth (meters) per pixel.
class MetalFieldRenderer {
 public:
  MetalFieldRenderer();
  ~MetalFieldRenderer();

  MetalFieldRenderer(const MetalFieldRenderer&) = delete;
  MetalFieldRenderer& operator=(const MetalFieldRenderer&) = delete;

  bool IsAvailable() const noexcept;

  // Sets the FieldLayout used to generate the built-in procedural 3D PBR field
  // and align loaded .glb CAD meshes.
  void SetFieldLayout(const FieldLayout& layout);

  // Loads a glTF 2.0 .glb model from disk, uploading GPU buffers and decoding
  // embedded textures off-lock. Fails closed without disturbing the active
  // scene if the file is missing, truncated, or malformed.
  bool LoadGlbFile(const std::filesystem::path& path,
                   std::string* error = nullptr);

  // Reverts to the built-in procedural 3D PBR FRC field mesh.
  void ClearGlbFile();

  // Returns the active loaded .glb path, or empty string when using procedural.
  std::string ActiveGlbPath() const;

  // Returns culling and shared-cache telemetry from the most recent load/render.
  MetalRenderStats LastRenderStats() const;

  // Renders full-resolution BGRA8 frame (4 bytes/pixel, tightly packed) and
  // optionally writes linear optical Z depth in meters into `depth_m_out`.
  // Returns ground-truth metadata for rendered, non-occluded AprilTags.
  std::vector<RenderedTagGroundTruth> RenderFrame(
      const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
      const CameraExtrinsics& extrinsics,
      const gpu_apriltags::SE3& T_field_robot,
      const SyntheticRenderOptions& opts, std::vector<uint8_t>& bgra_out,
      std::vector<float>* depth_m_out = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vision
