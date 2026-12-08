#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/camera_source.hpp"

namespace talos_vision {

inline constexpr std::string_view kRecordingDevicePrefix = "recording:";

// Zero-OpenCV recorded footage CameraSource supporting:
//   1. timestamps.csv (`file,pts_ns`) + BMP frames,
//   2. vision::FrameRecorder directories (`<capture_ns>_<reason>.{bmp,json}`),
//   3. plain sorted `.bmp` frame directories paced at configured fps.
class RecordedCameraSource final : public vision::CameraSource {
 public:
  enum class Pacing {
    kRealtime,
    kManual,
  };

  using HostClock = std::function<std::int64_t()>;

  RecordedCameraSource(const vision::CameraSourceConfig& config, Pacing pacing,
                       HostClock host_clock = {},
                       std::string recording_camera_name = {});
  ~RecordedCameraSource() override;

  RecordedCameraSource(const RecordedCameraSource&) = delete;
  RecordedCameraSource& operator=(const RecordedCameraSource&) = delete;

  std::uint32_t camera_id() const override;
  std::string device_id() const override;
  std::string name() const override;

  std::vector<vision::CameraMode> SupportedModes() const override;
  vision::CameraMode CurrentMode() const override;
  bool SetMode(const vision::CameraMode& mode) override;
  vision::CameraControls GetControls() const override;
  bool SetControls(const vision::CameraControls& controls) override;
  bool controls_applied() const override;

  void SetFrameCallback(vision::FrameCallback callback) override;
  void SetConnectionCallback(vision::ConnectionCallback callback) override;

  bool Start() override;
  void Stop() override;

  bool IsRunning() const override;
  bool IsConnected() const override;
  std::uint64_t dropped_frames() const override;
  // Emitted capture_time_ns is mapped onto the host/node clock using a fixed
  // offset captured at the first emitted frame (preserving exact recorded
  // inter-frame spacing), while FrameMetadata::raw_timestamp_ns retains pts_ns.
  vision::ClockDomain clock_domain() const override;

  std::size_t DeliverUntil(
      std::int64_t now_ns,
      std::size_t max_frames = std::numeric_limits<std::size_t>::max());
  bool HasDueFrame(std::int64_t now_ns) const;
  std::size_t frame_count() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Default camera source factory for robot camera nodes: dispatches
// `recording:<dir>` to RecordedCameraSource, everything else to
// vision::CreatePlatformCameraSource (@vision//core/capture).
std::unique_ptr<vision::CameraSource> CreateRobotCameraSource(
    const vision::CameraSourceConfig& config);

}  // namespace talos_vision
