#include "talos_vision/recorded_source.hpp"

#include <memory>

#include "core/capture/camera_factory.hpp"

namespace talos_vision {

std::unique_ptr<vision::CameraSource> CreateRobotCameraSource(
    const vision::CameraSourceConfig& config) {
  if (config.device_path.starts_with(kRecordingDevicePrefix)) {
    return std::make_unique<RecordedCameraSource>(
        config, RecordedCameraSource::Pacing::kRealtime);
  }
  return vision::CreatePlatformCameraSource(config);
}

}  // namespace talos_vision
