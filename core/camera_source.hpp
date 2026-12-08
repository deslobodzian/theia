#pragma once

#include <cmath>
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

enum class CameraFault : uint32_t {
  kNone = 0,
  kPermissionDenied = 1,
  kDeviceInUse = 2,
  kBusDropped = 3,
  kOpenFailed = 4,
};

constexpr std::string_view CameraFaultToString(CameraFault fault) noexcept {
  switch (fault) {
    case CameraFault::kNone:
      return "none";
    case CameraFault::kPermissionDenied:
      return "permission_denied";
    case CameraFault::kDeviceInUse:
      return "device_in_use";
    case CameraFault::kBusDropped:
      return "bus_dropped";
    case CameraFault::kOpenFailed:
      return "open_failed";
  }
  return "none";
}

constexpr std::string_view CameraFaultDescription(CameraFault fault) noexcept {
  switch (fault) {
    case CameraFault::kNone:
      return "";
    case CameraFault::kPermissionDenied:
      return "Camera permission denied by macOS. Enable Camera access in "
             "System Settings > Privacy & Security > Camera.";
    case CameraFault::kDeviceInUse:
      return "Camera is currently in use by another application or process.";
    case CameraFault::kBusDropped:
      return "Camera disconnected or dropped off the USB bus.";
    case CameraFault::kOpenFailed:
      return "Failed to open camera device.";
  }
  return "";
}

struct ControlCapabilities {
  bool manual_exposure_supported{true};
  bool manual_gain_supported{true};
  double min_exposure_ms{0.1};
  double max_exposure_ms{100.0};
  double min_gain{0.0};
  double max_gain{100.0};
  std::string notes;

  bool operator==(const ControlCapabilities&) const = default;
};

struct ControlReadback {
  CameraControls requested{};
  CameraControls actual{};
  bool exposure_mismatch{false};
  bool gain_mismatch{false};
  std::string warning;

  bool operator==(const ControlReadback&) const = default;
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
  std::string stable_key;
  std::string usb_port;
  ControlCapabilities capabilities{};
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
  std::string stable_key;  // Stable AVFoundation uniqueID / USB port path
  std::string usb_port;    // Human-readable physical USB port path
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
  virtual std::string stable_key() const { return device_id(); }
  virtual std::string usb_port() const { return ""; }

  virtual std::vector<CameraMode> SupportedModes() const = 0;
  virtual CameraMode CurrentMode() const = 0;
  virtual CameraMode RequestedMode() const { return CurrentMode(); }
  virtual CameraMode NegotiatedMode() const { return CurrentMode(); }
  virtual bool mode_mismatch() const {
    const auto req = RequestedMode();
    const auto neg = NegotiatedMode();
    return req.width != neg.width || req.height != neg.height ||
           std::abs(req.fps - neg.fps) > 1.0;
  }
  virtual bool SetMode(const CameraMode& mode) = 0;

  virtual CameraControls GetControls() const = 0;
  virtual bool SetControls(const CameraControls& controls) = 0;
  virtual ControlCapabilities GetControlCapabilities() const { return {}; }
  virtual ControlReadback GetActualControls() const {
    ControlReadback rb;
    rb.requested = GetControls();
    rb.actual = rb.requested;
    return rb;
  }

  virtual void SetFrameCallback(FrameCallback callback) = 0;
  virtual void SetConnectionCallback(ConnectionCallback callback) = 0;

  virtual bool Start() = 0;
  virtual void Stop() = 0;
  virtual bool IsRunning() const = 0;
  virtual bool IsConnected() const = 0;
  virtual bool IsRecovering() const { return false; }
  virtual bool IsStarting() const { return false; }
  virtual uint64_t dropped_frames() const { return 0; }
  virtual bool controls_applied() const {
    const auto rb = GetActualControls();
    return !rb.exposure_mismatch && !rb.gain_mismatch;
  }

  virtual CameraFault fault() const { return CameraFault::kNone; }
  virtual std::string fault_message() const { return ""; }

  virtual ClockDomain clock_domain() const {
    return ClockDomain::kHostMonotonic;
  }
  virtual bool shared_clock() const {
    return clock_domain() == ClockDomain::kHostMonotonic;
  }
};

}  // namespace vision
