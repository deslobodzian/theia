#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "core/backends/gpu_apriltag_backend.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"

namespace vision {
namespace {

bool ContainsIgnoreCase(const std::string& haystack,
                        const std::string& needle) {
  if (needle.empty()) return true;
  for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (size_t j = 0; j < needle.size(); ++j) {
      const char a = haystack[i + j];
      const char b = needle[j];
      const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a + ('a' - 'A')) : a;
      const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b + ('a' - 'A')) : b;
      if (la != lb) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

TEST(MetalBackendRequiredTest, GpuBackendFactoryReturnsMetalWithoutCpuFallback) {
  ASSERT_TRUE(IsMetalGpuDetectorAvailable())
      << "Metal GPU detector must be available when metal backend is required";
  ASSERT_TRUE(VisionPipeline::IsGpuBackendAvailable());

  DetectorSettings settings;
  settings.backend = "metal";
  const auto cam_model = gpu_apriltags::CameraModel::make_brown_conrady(
      820.0, 820.0, 640.0, 360.0, 1280, 720, -0.08, 0.02, 0.0005, -0.0003);

  const auto backend = CreateGpuAprilTagBackend(settings, cam_model);
  ASSERT_NE(backend, nullptr)
      << "CreateGpuAprilTagBackend returned nullptr for backend=\"metal\"";
  EXPECT_TRUE(backend->is_gpu())
      << "Expected GPU backend, got name=" << backend->name();
  EXPECT_TRUE(ContainsIgnoreCase(backend->name(), "gpu"))
      << "Backend name missing 'gpu': " << backend->name();
  EXPECT_TRUE(ContainsIgnoreCase(backend->name(), "metal"))
      << "Backend name missing 'metal': " << backend->name();
  EXPECT_FALSE(ContainsIgnoreCase(backend->name(), "cpu"))
      << "Backend fell back to CPU: " << backend->name();
}

TEST(MetalBackendRequiredTest, PipelineRunsMetalOnSyntheticFrameWithoutCpuFallback) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_brown_conrady(
      820.0, 820.0, 640.0, 360.0, 1280, 720, -0.08, 0.02, 0.0005, -0.0003);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.05, 0.50, 0.0, -4.0, 0.0);
  const auto T_true = MakeFieldRobotPose(2.6, 3.9, 0.12, 0.0);

  std::vector<uint8_t> gray;
  const auto gt_tags =
      RenderFieldTagsGray8(layout, cam_model, extrinsics, T_true, gray);
  ASSERT_GE(gt_tags.size(), 2u);

  FrameMetadata meta;
  meta.camera_id = 0;
  meta.sequence_number = 1;
  meta.capture_time_ns = 123456789LL;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, gray);

  PipelineConfig cfg;
  cfg.camera_name = "metal_required_cam";
  cfg.detector.backend = "metal";
  cfg.detector.min_decision_margin = 15.0;
  cfg.camera_model = cam_model;
  cfg.extrinsics = extrinsics;
  cfg.layout = layout;

  VisionPipeline pipeline(cfg);
  const std::string active_name = pipeline.ActiveBackendName();
  EXPECT_TRUE(ContainsIgnoreCase(active_name, "gpu")) << active_name;
  EXPECT_TRUE(ContainsIgnoreCase(active_name, "metal")) << active_name;
  EXPECT_FALSE(ContainsIgnoreCase(active_name, "cpu")) << active_name;

  const auto res = pipeline.ProcessFrame(frame);
  ASSERT_TRUE(res.success) << res.error_message;
  EXPECT_TRUE(ContainsIgnoreCase(res.backend_name, "gpu"))
      << "ProcessFrame did not run GPU backend: " << res.backend_name;
  EXPECT_TRUE(ContainsIgnoreCase(res.backend_name, "metal"))
      << "ProcessFrame did not run Metal backend: " << res.backend_name;
  EXPECT_FALSE(ContainsIgnoreCase(res.backend_name, "cpu"))
      << "ProcessFrame fell back to CPU: " << res.backend_name;
  EXPECT_GE(res.tags.size(), 2u) << "backend=" << res.backend_name;
  EXPECT_TRUE(res.pose.valid) << "backend=" << res.backend_name;
}

}  // namespace
}  // namespace vision
