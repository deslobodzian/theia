#pragma once

#include <memory>

#include "core/camera_source.hpp"
#include "core/recording_source.hpp"

namespace talos_vision {

using vision::kRecordingDevicePrefix;
using RecordedCameraSource = vision::RecordedCameraSource;

// Default camera source factory for robot camera nodes: dispatches
// `recording:<dir>` to vision::RecordedCameraSource, everything else to
// vision::CreatePlatformCameraSource (@vision//core/capture).
std::unique_ptr<vision::CameraSource> CreateRobotCameraSource(
    const vision::CameraSourceConfig& config);

}  // namespace talos_vision
