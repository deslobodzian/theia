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

// Default capture mode and camera control ranges (typical FRC global-shutter
// UVC sensor such as OV9281 at 1280x720 @ 60 FPS).
inline constexpr uint32_t kDefaultCameraWidthPx = 1280;
inline constexpr uint32_t kDefaultCameraHeightPx = 720;
inline constexpr double kDefaultCameraFps = 60.0;
inline constexpr double kDefaultExposureMs = 5.0;
inline constexpr double kDefaultMinExposureMs = 0.1;
inline constexpr double kDefaultMaxExposureMs = 100.0;
inline constexpr double kDefaultMinGain = 0.0;
inline constexpr double kDefaultMaxGain = 100.0;
// Approximate 1/60 s frame-period fallback exposure when manual control is
// unsupported by the OS camera driver.
inline constexpr double kDefaultFallbackExposureMs = 16.6;

// Motion-blur-capped venue auto-exposure bounds (milliseconds).
inline constexpr double kMinBlurCappedMaxExposureMs = 0.2;
inline constexpr double kMaxBlurCappedMaxExposureMs = 20.0;
inline constexpr double kDefaultBlurCappedMaxExposureMs = 2.5;

constexpr bool IsValidBlurCappedMaxExposureMs(double ms) noexcept {
  return std::isfinite(ms) && ms >= kMinBlurCappedMaxExposureMs &&
         ms <= kMaxBlurCappedMaxExposureMs;
}

// Mode-negotiation and UVC/V4L2 control readback tolerances shared between
// macOS AVFoundation and Linux V4L2 capture backends.
inline constexpr double kModeFpsMismatchTolerance = 1.0;
inline constexpr double kExposureReadbackAbsTolMs = 0.5;
inline constexpr double kExposureReadbackRelTol = 0.15;
inline constexpr double kGainReadbackAbsTol = 2.0;
// UVC 1.1/1.5 & V4L2 EXPOSURE_ABSOLUTE uses 100 us ticks (10 ticks per ms).
inline constexpr double kUvcExposureUnitsPerMs = 10.0;

constexpr double ExposureReadbackToleranceMs(
    double requested_exposure_ms) noexcept {
  const double rel = kExposureReadbackRelTol * requested_exposure_ms;
  return (rel > kExposureReadbackAbsTolMs) ? rel : kExposureReadbackAbsTolMs;
}

struct CameraMode {
  uint32_t width{kDefaultCameraWidthPx};
  uint32_t height{kDefaultCameraHeightPx};
  double fps{kDefaultCameraFps};
  PixelFormat format{PixelFormat::kGray8};

  constexpr auto operator<=>(const CameraMode&) const = default;
  constexpr bool operator==(const CameraMode&) const = default;
};

struct CameraControls {
  double exposure_ms{kDefaultExposureMs};
  double gain{0.0};
  bool auto_exposure{false};
  bool auto_gain{true};
  bool blur_capped_ae{false};
  double max_auto_exposure_ms{kDefaultBlurCappedMaxExposureMs};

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
  double min_exposure_ms{kDefaultMinExposureMs};
  double max_exposure_ms{kDefaultMaxExposureMs};
  double min_gain{kDefaultMinGain};
  double max_gain{kDefaultMaxGain};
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

// macOS AVFoundation UVC AVCaptureDevice.uniqueID layout:
// "0x" + 1..8 hex USB locationID digits + 8 trailing hex VID/PID digits (VVVVPPPP).
inline constexpr size_t kMacOsUsbHexPrefixChars = 2;
inline constexpr size_t kUsbVidHexDigits = 4;
inline constexpr size_t kUsbPidHexDigits = 4;
inline constexpr size_t kUsbVidPidHexDigits =
    kUsbVidHexDigits + kUsbPidHexDigits;
inline constexpr size_t kMinMacOsUsbLocationHexDigits = 1;
inline constexpr size_t kMaxMacOsUsbLocationHexDigits = 8;
inline constexpr size_t kMinMacOsUsbUniqueIdHexDigits =
    kMinMacOsUsbLocationHexDigits + kUsbVidPidHexDigits;
inline constexpr size_t kMaxMacOsUsbUniqueIdHexDigits =
    kMaxMacOsUsbLocationHexDigits + kUsbVidPidHexDigits;

// Extracts a portable lowercase USB hardware fingerprint ("usb:<vid4>:<pid4>")
// from a macOS AVFoundation UVC `uniqueID` (e.g. "0x21240000af12076" ->
// "usb:0af1:2076"). Fails closed (returns "") for non-UVC IDs (UUIDs),
// malformed hex, missing location digits, or zero VID/PID.
inline std::string ExtractMacOsUsbVidPidFromUniqueId(
    std::string_view unique_id) {
  if (unique_id.size() <
          kMacOsUsbHexPrefixChars + kMinMacOsUsbUniqueIdHexDigits ||
      unique_id.size() >
          kMacOsUsbHexPrefixChars + kMaxMacOsUsbUniqueIdHexDigits) {
    return "";
  }
  if (unique_id[0] != '0' || (unique_id[1] != 'x' && unique_id[1] != 'X')) {
    return "";
  }
  const std::string_view hex = unique_id.substr(kMacOsUsbHexPrefixChars);
  for (char ch : hex) {
    const bool is_digit = (ch >= '0' && ch <= '9');
    const bool is_lower = (ch >= 'a' && ch <= 'f');
    const bool is_upper = (ch >= 'A' && ch <= 'F');
    if (!is_digit && !is_lower && !is_upper) {
      return "";
    }
  }
  auto to_lower_hex = [](std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
      if (ch >= 'A' && ch <= 'F') {
        ch = static_cast<char>(ch - 'A' + 'a');
      }
    }
    return out;
  };
  const std::string_view tail = hex.substr(hex.size() - kUsbVidPidHexDigits);
  const std::string vid = to_lower_hex(tail.substr(0, kUsbVidHexDigits));
  const std::string pid =
      to_lower_hex(tail.substr(kUsbVidHexDigits, kUsbPidHexDigits));
  if (vid == "0000" || pid == "0000") {
    return "";
  }
  return "usb:" + vid + ":" + pid;
}

struct CaptureDevice {
  std::string id;
  std::string name;
  std::vector<CameraMode> modes;
  std::string stable_key;
  std::string usb_port;
  std::string hardware_id;
  ControlCapabilities capabilities{};
};

struct CameraSourceConfig {
  uint32_t camera_id{0};
  std::string name{"camera"};
  std::string device_path;  // OS device id, or "synthetic"
  uint32_t width{kDefaultCameraWidthPx};
  uint32_t height{kDefaultCameraHeightPx};
  double fps{kDefaultCameraFps};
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
           std::abs(req.fps - neg.fps) > kModeFpsMismatchTolerance;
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
