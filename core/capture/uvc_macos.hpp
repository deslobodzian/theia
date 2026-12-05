#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/camera_source.hpp"

namespace vision {

// Parsed USB identifiers extracted from a macOS AVFoundation AVCaptureDevice
// `uniqueID` (e.g. "0x142000000c456366" -> location_id=0x14200000, vid=0x0c45,
// pid=0x6366).
struct UvcDeviceMatch {
  uint32_t location_id{0};
  uint16_t vendor_id{0};
  uint16_t product_id{0};
  bool has_location{false};
  bool has_vid_pid{false};
};

// Pure C++ parser for AVFoundation UVC uniqueIDs.
UvcDeviceMatch ParseAVFoundationUniqueId(std::string_view unique_id) noexcept;

// Pure-IOKit UVC 1.1/1.5 Camera Terminal (CT) & Processing Unit (PU) control
// interface for macOS USB cameras (e.g. Arducam OV9281 global shutter).
// Uses non-exclusive USB control-pipe transfers (DeviceRequestTO) so it works
// concurrently alongside an active AVCaptureSession without seizing the device.
class MacUvcController {
 public:
  MacUvcController() = default;
  ~MacUvcController();

  MacUvcController(const MacUvcController&) = delete;
  MacUvcController& operator=(const MacUvcController&) = delete;

  // Locates and initializes UVC control descriptors matching `avf_unique_id`.
  // Returns false gracefully for non-UVC cameras (e.g. Continuity / built-in
  // Apple ISP cameras), leaving QueryCapabilities() reporting unsupported.
  bool OpenForUniqueId(std::string_view avf_unique_id);
  void Close();
  bool is_open() const noexcept { return open_; }

  ControlCapabilities QueryCapabilities() const;

  bool SetAutoExposure(bool enable);
  bool SetExposureMs(double exposure_ms);
  bool SetGain(double gain, bool auto_gain);
  bool ReadActualControls(CameraControls* actual_out) const;

  std::string usb_serial() const { return usb_serial_; }
  uint32_t location_id() const noexcept { return location_id_; }

 private:
  struct Impl;
  Impl* impl_{nullptr};
  bool open_{false};
  uint32_t location_id_{0};
  std::string usb_serial_;
};

}  // namespace vision
