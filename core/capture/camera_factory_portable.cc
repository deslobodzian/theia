#include "core/capture/camera_factory.hpp"

namespace vision {

std::vector<CaptureDevice> EnumerateCaptureDevices() { return {}; }

std::unique_ptr<CameraSource> CreatePlatformCameraSource(
    const CameraSourceConfig& /*config*/) {
  return nullptr;
}

}  // namespace vision
