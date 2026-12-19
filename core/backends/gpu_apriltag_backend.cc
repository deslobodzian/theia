#include "core/backends/gpu_apriltag_backend.hpp"

#include <algorithm>
#include <mutex>

#include "core/time.hpp"
#if defined(__APPLE__)
#include "gpu_apriltags/detector.hpp"
#endif

namespace vision {

ResolvedGpuDetectorModes ResolveGpuDetectorModes(
    const DetectorSettings& settings) noexcept {
  ResolvedGpuDetectorModes out;
  out.pipeline_mode = settings.gpu_pipeline_mode;
  out.roi_mode = settings.gpu_roi_mode;
  if (settings.backend == "metal" || settings.backend == "dense") {
    out.pipeline_mode = gpu_apriltags::PipelineMode::DenseAprilTag3;
  } else if (settings.backend == "sparse") {
    out.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
  } else if (settings.backend == "esm") {
    out.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
    out.roi_mode = gpu_apriltags::RoiMode::DirectEsmTracking;
  }
  return out;
}

#if defined(__APPLE__)
namespace {

// Permissive GPU decision-margin pre-filter so AprilTagStage applies the
// user's margin gate and keeps rejected tags visible in UI/recording diagnostics.
constexpr float kGpuPreFilterMinDecisionMargin = 5.0f;
// Hardware quad-extractor minimum edge length floor in pixels.
constexpr uint32_t kGpuMinTagPxFloor = 12u;

gpu_apriltags::TagFamilyId ParseFamilyId(const std::string& name) noexcept {
  if (name == "tag25h9") return gpu_apriltags::TagFamilyId::Tag25h9;
  if (name == "tag16h5") return gpu_apriltags::TagFamilyId::Tag16h5;
  if (name == "tagStandard41h12") {
    return gpu_apriltags::TagFamilyId::TagStandard41h12;
  }
  return gpu_apriltags::TagFamilyId::Tag36h11;
}

std::string FamilyName(gpu_apriltags::TagFamilyId id) {
  switch (id) {
    case gpu_apriltags::TagFamilyId::Tag36h11:
      return "tag36h11";
    case gpu_apriltags::TagFamilyId::Tag25h9:
      return "tag25h9";
    case gpu_apriltags::TagFamilyId::Tag16h5:
      return "tag16h5";
    case gpu_apriltags::TagFamilyId::TagStandard41h12:
      return "tagStandard41h12";
    case gpu_apriltags::TagFamilyId::Custom:
      return "custom";
  }
  return "tag36h11";
}

gpu_apriltags::CameraIntrinsics ToGpuIntrinsics(
    const gpu_apriltags::CameraModel& cam) noexcept {
  gpu_apriltags::CameraIntrinsics intr;
  intr.model = cam.distortion_model;
  intr.fx = static_cast<float>(cam.fx);
  intr.fy = static_cast<float>(cam.fy);
  intr.cx = static_cast<float>(cam.cx);
  intr.cy = static_cast<float>(cam.cy);
  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    intr.k1 = static_cast<float>(cam.fisheye_k[0]);
    intr.k2 = static_cast<float>(cam.fisheye_k[1]);
    intr.k3 = static_cast<float>(cam.fisheye_k[2]);
    intr.k4 = static_cast<float>(cam.fisheye_k[3]);
  } else if (cam.distortion_model ==
             gpu_apriltags::DistortionModel::BrownConrady) {
    intr.k1 = static_cast<float>(cam.k1);
    intr.k2 = static_cast<float>(cam.k2);
    intr.p1 = static_cast<float>(cam.p1);
    intr.p2 = static_cast<float>(cam.p2);
    intr.k3 = static_cast<float>(cam.k3);
    intr.k4 = static_cast<float>(cam.k4);
    intr.k5 = static_cast<float>(cam.k5);
    intr.k6 = static_cast<float>(cam.k6);
  }
  return intr;
}

gpu_apriltags::DetectorConfig BuildGpuConfig(
    const DetectorSettings& settings, const gpu_apriltags::CameraModel& cam) {
  gpu_apriltags::DetectorConfig cfg;
  cfg.families = {ParseFamilyId(settings.family)};
  cfg.quad_decimate = std::max(kMinQuadDecimate, settings.quad_decimate);
  cfg.quad_sigma = std::max(kMinQuadSigma, settings.quad_sigma);
  cfg.refine_edges = settings.refine_edges;
  cfg.refine_photometric_interior = settings.refine_photometric_interior;
  cfg.max_hamming = static_cast<uint32_t>(
      std::clamp(settings.max_hamming, kMinHamming, kMaxHamming));
  cfg.allow_contiguous_3bit = settings.allow_contiguous_3bit;
  // Let VisionPipeline apply the user's decision margin gate so rejected tags
  // remain visible in diagnostics / recording / UI with reject_reason.
  cfg.min_decision_margin = kGpuPreFilterMinDecisionMargin;
  cfg.min_tag_px = std::max(kGpuMinTagPxFloor, settings.min_tag_px);
  cfg.camera = ToGpuIntrinsics(cam);

  const auto modes = ResolveGpuDetectorModes(settings);
  cfg.pipeline_mode = modes.pipeline_mode;
  cfg.roi.mode = modes.roi_mode;
  return cfg;
}

bool CameraIntrinsicsEqual(const gpu_apriltags::CameraIntrinsics& a,
                           const gpu_apriltags::CameraIntrinsics& b) noexcept {
  return a.model == b.model && a.fx == b.fx && a.fy == b.fy && a.cx == b.cx &&
         a.cy == b.cy && a.k1 == b.k1 && a.k2 == b.k2 && a.p1 == b.p1 &&
         a.p2 == b.p2 && a.k3 == b.k3 && a.k4 == b.k4 && a.k5 == b.k5 &&
         a.k6 == b.k6;
}

bool GpuConfigEqualsIgnoringRoi(const gpu_apriltags::DetectorConfig& a,
                                 const gpu_apriltags::DetectorConfig& b) noexcept {
  return a.families == b.families && a.quad_decimate == b.quad_decimate &&
         a.quad_sigma == b.quad_sigma && a.refine_edges == b.refine_edges &&
         a.refine_photometric_interior == b.refine_photometric_interior &&
         a.max_hamming == b.max_hamming &&
         a.allow_contiguous_3bit == b.allow_contiguous_3bit &&
         a.min_decision_margin == b.min_decision_margin &&
         a.min_tag_px == b.min_tag_px && a.pipeline_mode == b.pipeline_mode &&
         CameraIntrinsicsEqual(a.camera, b.camera);
}

bool GpuConfigEquals(const gpu_apriltags::DetectorConfig& a,
                     const gpu_apriltags::DetectorConfig& b) noexcept {
  return GpuConfigEqualsIgnoringRoi(a, b) && a.roi.mode == b.roi.mode;
}

class GpuAprilTagBackendImpl final : public DetectorBackend {
 public:
  GpuAprilTagBackendImpl(const DetectorSettings& settings,
                         const gpu_apriltags::CameraModel& camera)
      : settings_(settings), camera_(camera) {
    RebuildLocked();
  }

  std::string name() const override {
    std::lock_guard lock(mutex_);
    if (settings_.backend == "esm") return "gpu-metal-esm";
    if (settings_.backend == "sparse") return "gpu-metal-sparse";
    if (settings_.backend == "metal" || settings_.backend == "dense") {
      return "gpu-metal-dense";
    }
    if (settings_.gpu_roi_mode == gpu_apriltags::RoiMode::DirectEsmTracking) {
      return "gpu-metal-esm";
    }
    if (settings_.gpu_pipeline_mode ==
        gpu_apriltags::PipelineMode::SparseMegakernel) {
      return "gpu-metal-sparse";
    }
    return "gpu-metal-dense";
  }

  bool is_gpu() const override { return true; }

  void UpdateSettings(const DetectorSettings& settings) override {
    std::lock_guard lock(mutex_);
    if (settings == settings_) return;
    const auto prev_cfg = BuildGpuConfig(settings_, camera_);
    const auto next_cfg = BuildGpuConfig(settings, camera_);
    settings_ = settings;
    if (!detector_) {
      RebuildLocked();
      return;
    }
    if (GpuConfigEquals(prev_cfg, next_cfg)) {
      // Non-GPU fields (e.g. min_decision_margin, cpu_threads) changed: avoid
      // recompiling Metal shaders.
      return;
    }
    if (GpuConfigEqualsIgnoringRoi(prev_cfg, next_cfg)) {
      detector_->set_roi_config(next_cfg.roi);
      return;
    }
    RebuildLocked();
  }

  BackendDetectionOutput Detect(
      const uint8_t* gray, uint32_t width, uint32_t height, uint32_t stride,
      const gpu_apriltags::CameraModel& camera) override {
    return DetectWithBacking(gray, width, height, stride, camera, 0u);
  }

  BackendDetectionOutput DetectWithBacking(
      const uint8_t* gray, uint32_t width, uint32_t height, uint32_t stride,
      const gpu_apriltags::CameraModel& camera,
      size_t backing_bytes) override {
    BackendDetectionOutput out;
    if (!gray || width == 0 || height == 0) return out;

    std::lock_guard lock(mutex_);
    if (camera.distortion_model != camera_.distortion_model ||
        camera.width != camera_.width || camera.height != camera_.height ||
        camera.fx != camera_.fx || camera.fy != camera_.fy ||
        camera.cx != camera_.cx || camera.cy != camera_.cy ||
        camera.k1 != camera_.k1 || camera.k2 != camera_.k2 ||
        camera.p1 != camera_.p1 || camera.p2 != camera_.p2 ||
        camera.k3 != camera_.k3 || camera.k4 != camera_.k4 ||
        camera.k5 != camera_.k5 || camera.k6 != camera_.k6 ||
        camera.fisheye_k != camera_.fisheye_k) {
      camera_ = camera;
      RebuildLocked();
    }
    if (!detector_) return out;

    gpu_apriltags::ImageView view{gray, width, height,
                                  stride == 0 ? width : stride, backing_bytes};
    const auto res = detector_->detect(view);
    out.gpu_time_us = res.stats.timings.total_gpu_ms * kUsPerMs;
    const bool esm_active =
        (ResolveGpuDetectorModes(settings_).roi_mode ==
         gpu_apriltags::RoiMode::DirectEsmTracking);
    out.tracked_with_esm =
        (esm_active && res.stats.active_tiles == 0 && !res.detections.empty());
    out.tags.reserve(res.detections.size());
    for (const auto& d : res.detections) {
      TagDetection td;
      td.tag_id = static_cast<int32_t>(d.id);
      td.family = FamilyName(d.family);
      td.hamming = static_cast<int32_t>(d.hamming);
      td.decision_margin = static_cast<double>(d.decision_margin);
      td.center_px = {static_cast<double>(d.center[0]),
                      static_cast<double>(d.center[1])};
      for (size_t i = 0; i < 4; ++i) {
        td.corners_px[i] = {static_cast<double>(d.corners[i][0]),
                            static_cast<double>(d.corners[i][1])};
        td.corner_cov[i] = {static_cast<double>(d.corner_cov[i][0]),
                            static_cast<double>(d.corner_cov[i][1]),
                            static_cast<double>(d.corner_cov[i][2])};
      }
      td.has_corner_cov = d.has_corner_cov;
      out.tags.push_back(std::move(td));
    }
    return out;
  }

 private:
  void RebuildLocked() {
    detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(
        BuildGpuConfig(settings_, camera_));
  }

  mutable std::mutex mutex_;
  DetectorSettings settings_;
  gpu_apriltags::CameraModel camera_;
  std::unique_ptr<gpu_apriltags::GpuAprilTagDetector> detector_;
};

}  // namespace

bool IsMetalGpuDetectorAvailable() noexcept {
  static const bool kAvailable =
      gpu_apriltags::GpuAprilTagDetector::is_metal_available();
  return kAvailable;
}

std::shared_ptr<DetectorBackend> CreateGpuAprilTagBackend(
    const DetectorSettings& settings,
    const gpu_apriltags::CameraModel& camera_model) {
  if (!IsMetalGpuDetectorAvailable()) return nullptr;
  return std::make_shared<GpuAprilTagBackendImpl>(settings, camera_model);
}

#else

bool IsMetalGpuDetectorAvailable() noexcept { return false; }

std::shared_ptr<DetectorBackend> CreateGpuAprilTagBackend(
    const DetectorSettings& /*settings*/,
    const gpu_apriltags::CameraModel& /*camera_model*/) {
  return nullptr;
}

#endif

}  // namespace vision
