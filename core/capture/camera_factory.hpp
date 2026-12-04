#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/camera_source.hpp"
#include "core/field_layout.hpp"

namespace vision {

// Enumerates native OS capture devices (AVFoundation on macOS, V4L2 on Linux).
std::vector<CaptureDevice> EnumerateCaptureDevices();

// Creates a native OS camera source for the given configuration.
std::unique_ptr<CameraSource> CreatePlatformCameraSource(
    const CameraSourceConfig& config);

// Synthetic animated 3D AprilTag camera source for testing and live demo mode.
class SyntheticCameraSource final : public CameraSource {
 public:
  struct Options {
    CameraSourceConfig source{};
    gpu_apriltags::CameraModel camera_model =
        gpu_apriltags::CameraModel::make_pinhole(820.0, 820.0, 640.0, 360.0,
                                                 1280, 720);
    CameraExtrinsics extrinsics =
        CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);
    FieldLayout layout = MakeDefaultDemoFieldLayout();
    SyntheticRenderOptions render{};
    // Center of smooth demo motion on the field (meters).
    double center_x_m{2.8};
    double center_y_m{4.0};
    double orbit_radius_x_m{0.85};
    double orbit_radius_y_m{0.75};
    double yaw_sweep_rad{0.28};
    double cycle_period_s{12.0};
  };

  explicit SyntheticCameraSource(Options options);
  ~SyntheticCameraSource() override;

  uint32_t camera_id() const override { return options_.source.camera_id; }
  std::string device_id() const override { return "synthetic"; }
  std::string name() const override { return options_.source.name; }

  std::vector<CameraMode> SupportedModes() const override;
  CameraMode CurrentMode() const override;
  bool SetMode(const CameraMode& mode) override;

  CameraControls GetControls() const override;
  bool SetControls(const CameraControls& controls) override;

  void SetFrameCallback(FrameCallback callback) override;
  void SetConnectionCallback(ConnectionCallback callback) override;

  bool Start() override;
  void Stop() override;
  bool IsRunning() const override;
  bool IsConnected() const override;

  // Returns the synthetic ground-truth robot pose at the latest emitted frame.
  Pose2d LatestGroundTruthPose() const;
  void UpdateCameraModel(const gpu_apriltags::CameraModel& model);
  void UpdateFieldLayout(const FieldLayout& layout);

 private:
  void RunLoop();

  Options options_;
  mutable std::mutex mutex_;
  CameraMode mode_;
  CameraControls controls_;
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;
  Pose2d latest_truth_{};
  std::atomic<bool> running_{false};
  std::thread thread_;
};

}  // namespace vision
