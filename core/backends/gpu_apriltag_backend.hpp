#pragma once

#include <memory>

#include "core/detector.hpp"

namespace vision {

struct ResolvedGpuDetectorModes {
  gpu_apriltags::PipelineMode pipeline_mode{
      gpu_apriltags::PipelineMode::DenseAprilTag3};
  gpu_apriltags::RoiMode roi_mode{gpu_apriltags::RoiMode::AutoTileFilter};
};

// Resolves effective Metal GPU pipeline and ROI modes from DetectorSettings.
// Preserves explicit gpu_roi_mode (e.g. TemporalTracking, Disabled) for
// "auto", "metal", "dense", and "sparse"; "esm" selects SparseMegakernel +
// DirectEsmTracking.
ResolvedGpuDetectorModes ResolveGpuDetectorModes(
    const DetectorSettings& settings) noexcept;

bool IsMetalGpuDetectorAvailable() noexcept;

// Creates an Apple Silicon Metal GPU AprilTag backend powered by gpu-apriltags.
// Returns nullptr on non-macOS platforms or when Metal is unavailable.
std::shared_ptr<DetectorBackend> CreateGpuAprilTagBackend(
    const DetectorSettings& settings,
    const gpu_apriltags::CameraModel& camera_model);

}  // namespace vision
