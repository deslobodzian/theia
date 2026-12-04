#pragma once

#include <memory>

#include "core/detector.hpp"

namespace vision {

bool IsMetalGpuDetectorAvailable() noexcept;

// Creates an Apple Silicon Metal GPU AprilTag backend powered by gpu-apriltags.
// Returns nullptr on non-macOS platforms or when Metal is unavailable.
std::shared_ptr<DetectorBackend> CreateGpuAprilTagBackend(
    const DetectorSettings& settings,
    const gpu_apriltags::CameraModel& camera_model);

}  // namespace vision
