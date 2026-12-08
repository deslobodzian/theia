#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/camera_source.hpp"
#include "core/field_layout.hpp"
#include "gpu_apriltags/camera_model.hpp"

namespace vision {

inline constexpr std::string_view kRecordingDevicePrefix = "recording:";

struct RecordedCameraInfo {
  std::string camera_name;
  std::optional<int64_t> camera_id;
  size_t frame_count{0};
  uint32_t width{0};
  uint32_t height{0};
  double estimated_fps{0.0};
  std::optional<gpu_apriltags::CameraModel> camera_model;
  std::optional<CameraExtrinsics> extrinsics;
};

// Inspects `dir` for FrameRecorder sidecars (`*.{bmp,json}`), `timestamps.csv`
// + BMP frames, or plain `.bmp` frames, returning one entry per distinct
// recorded camera. Fails closed (empty vector + *error) if `dir` is invalid or
// contains no playable frames.
std::vector<RecordedCameraInfo> DiscoverRecordedCameras(
    const std::filesystem::path& dir, std::string* error = nullptr);

// Zero-OpenCV recorded footage CameraSource supporting:
//   1. timestamps.csv (`file,pts_ns`) + BMP frames,
//   2. FrameRecorder directories (`<stem>.{bmp,json}`),
//   3. plain sorted `.bmp` frame directories paced at configured fps.
//
// Emitted capture_time_ns is mapped onto the host/node clock using a fixed
// offset captured at the first emitted frame (preserving exact recorded
// inter-frame spacing unless replay_fps > 0), while FrameMetadata::raw_timestamp_ns
// retains the recorded pts_ns.
class RecordedCameraSource final : public CameraSource {
 public:
  enum class Pacing {
    kRealtime,
    kManual,
  };

  using HostClock = std::function<int64_t()>;

  struct Options {
    Pacing pacing{Pacing::kRealtime};
    HostClock host_clock{};
    std::string recording_camera_name;
    bool loop{false};
    double replay_fps{0.0};  // <= 0 preserves recorded inter-frame deltas
  };

  explicit RecordedCameraSource(const CameraSourceConfig& config);
  RecordedCameraSource(const CameraSourceConfig& config, Options options);
  RecordedCameraSource(const CameraSourceConfig& config, Pacing pacing,
                       HostClock host_clock = {},
                       std::string recording_camera_name = {});
  ~RecordedCameraSource() override;

  RecordedCameraSource(const RecordedCameraSource&) = delete;
  RecordedCameraSource& operator=(const RecordedCameraSource&) = delete;

  uint32_t camera_id() const override;
  std::string device_id() const override;
  std::string name() const override;

  std::vector<CameraMode> SupportedModes() const override;
  CameraMode CurrentMode() const override;
  CameraMode RequestedMode() const override;
  CameraMode NegotiatedMode() const override;
  bool SetMode(const CameraMode& mode) override;

  CameraControls GetControls() const override;
  bool SetControls(const CameraControls& controls) override;
  bool controls_applied() const override;

  void SetFrameCallback(FrameCallback callback) override;
  void SetConnectionCallback(ConnectionCallback callback) override;

  bool Start() override;
  void Stop() override;

  bool IsRunning() const override;
  bool IsConnected() const override;
  uint64_t dropped_frames() const override;
  CameraFault fault() const override;
  std::string fault_message() const override;
  ClockDomain clock_domain() const override;

  size_t DeliverUntil(
      int64_t now_ns,
      size_t max_frames = std::numeric_limits<size_t>::max());
  bool HasDueFrame(int64_t now_ns) const;
  size_t frame_count() const;
  uint64_t frames_emitted() const;
  uint64_t loop_count() const;
  std::string last_error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vision
