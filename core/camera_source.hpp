#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/frame.hpp"
#include "core/time.hpp"

namespace vision {

struct CameraMode {
  uint32_t width{1280};
  uint32_t height{720};
  double fps{60.0};
  PixelFormat format{PixelFormat::kGray8};

  constexpr auto operator<=>(const CameraMode&) const = default;
  constexpr bool operator==(const CameraMode&) const = default;
};

struct CameraControls {
  double exposure_ms{5.0};
  double gain{0.0};
  bool auto_exposure{false};
  bool auto_gain{true};

  constexpr auto operator<=>(const CameraControls&) const = default;
  constexpr bool operator==(const CameraControls&) const = default;
};

enum class ConnectionState : uint32_t {
  kConnected = 0,
  kDisconnected = 1,
  kError = 2,
};

constexpr std::string_view ConnectionStateToString(ConnectionState s) noexcept {
  switch (s) {
    case ConnectionState::kConnected:
      return "Connected";
    case ConnectionState::kDisconnected:
      return "Disconnected";
    case ConnectionState::kError:
      return "Error";
  }
  return "Unknown";
}

struct CaptureDevice {
  std::string id;
  std::string name;
  std::vector<CameraMode> modes;
};

struct CameraSourceConfig {
  uint32_t camera_id{0};
  std::string name{"camera"};
  std::string device_path;  // OS device id, or "synthetic"
  uint32_t width{1280};
  uint32_t height{720};
  double fps{60.0};
  PixelFormat format{PixelFormat::kGray8};
  CameraControls controls{};
  ThreadInitHook on_thread_start{};
};

using FrameCallback = std::function<void(const Frame& frame)>;
using ConnectionCallback =
    std::function<void(ConnectionState state, std::string_view message)>;

class CameraSource {
 public:
  virtual ~CameraSource() = default;

  virtual uint32_t camera_id() const = 0;
  virtual std::string device_id() const = 0;
  virtual std::string name() const = 0;

  virtual std::vector<CameraMode> SupportedModes() const = 0;
  virtual CameraMode CurrentMode() const = 0;
  virtual bool SetMode(const CameraMode& mode) = 0;

  virtual CameraControls GetControls() const = 0;
  virtual bool SetControls(const CameraControls& controls) = 0;

  virtual void SetFrameCallback(FrameCallback callback) = 0;
  virtual void SetConnectionCallback(ConnectionCallback callback) = 0;

  virtual bool Start() = 0;
  virtual void Stop() = 0;
  virtual bool IsRunning() const = 0;
  virtual bool IsConnected() const = 0;
  virtual uint64_t dropped_frames() const { return 0; }
  virtual bool controls_applied() const { return true; }
};

}  // namespace vision
