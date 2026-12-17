#include "core/capture/metal_field_renderer.hpp"

#include <algorithm>

namespace vision {

struct MetalFieldRenderer::Impl {
  std::string active_glb_path;
};

bool IsMetalFieldRendererAvailable() noexcept { return false; }

MetalFieldRenderer::MetalFieldRenderer() : impl_(std::make_unique<Impl>()) {}

MetalFieldRenderer::~MetalFieldRenderer() = default;

bool MetalFieldRenderer::IsAvailable() const noexcept { return false; }

void MetalFieldRenderer::SetFieldLayout(const FieldLayout& /*layout*/) {}

bool MetalFieldRenderer::LoadGlbFile(const std::filesystem::path& /*path*/,
                                     std::string* error) {
  if (error) {
    *error = "Metal 3D field renderer is unavailable on this platform";
  }
  return false;
}

void MetalFieldRenderer::ClearGlbFile() { impl_->active_glb_path.clear(); }

std::string MetalFieldRenderer::ActiveGlbPath() const {
  return impl_->active_glb_path;
}

MetalRenderStats MetalFieldRenderer::LastRenderStats() const { return {}; }

std::vector<RenderedTagGroundTruth> MetalFieldRenderer::RenderFrame(
    const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
    const CameraExtrinsics& extrinsics,
    const gpu_apriltags::SE3& T_field_robot,
    const SyntheticRenderOptions& opts, std::vector<uint8_t>& bgra_out,
    std::vector<float>* depth_m_out) {
  // Portable non-macOS fallback: expand CPU Gray8 render into tightly packed BGRA8.
  std::vector<uint8_t> gray;
  auto tags = RenderFieldTagsGray8(layout, camera, extrinsics, T_field_robot,
                                   gray, opts);
  const size_t pixels = gray.size();
  constexpr size_t kBgraBytesPerPixel = 4u;
  constexpr uint8_t kOpaqueAlpha = 255u;
  bgra_out.resize(pixels * kBgraBytesPerPixel);
  for (size_t i = 0; i < pixels; ++i) {
    const uint8_t v = gray[i];
    bgra_out[i * kBgraBytesPerPixel + 0u] = v;
    bgra_out[i * kBgraBytesPerPixel + 1u] = v;
    bgra_out[i * kBgraBytesPerPixel + 2u] = v;
    bgra_out[i * kBgraBytesPerPixel + 3u] = kOpaqueAlpha;
  }
  if (depth_m_out) {
    depth_m_out->assign(pixels, kMetalFieldFarDepthM);
  }
  return tags;
}

}  // namespace vision
