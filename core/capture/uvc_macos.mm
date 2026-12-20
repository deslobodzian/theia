#include "core/capture/uvc_macos.hpp"
#include "core/time.hpp"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOCFPlugIn.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/usb/IOUSBLib.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace vision {
namespace {

// UVC 1.1 / 1.5 constants (USB Video Class Specification).
constexpr uint8_t kUvcClassVideo = 0x0E;
constexpr uint8_t kUvcSubClassVideoControl = 0x01;
constexpr uint8_t kDescTypeInterface = 0x04;
constexpr uint8_t kDescTypeCsInterface = 0x24;
constexpr uint8_t kVcSubtypeInputTerminal = 0x02;
constexpr uint8_t kVcSubtypeProcessingUnit = 0x05;
constexpr uint16_t kIttCamera = 0x0201;

constexpr uint8_t kReqTypeClassInterfaceOut = 0x21;  // Host->Dev | Class | If
constexpr uint8_t kReqTypeClassInterfaceIn = 0xA1;   // Dev->Host | Class | If
constexpr uint8_t kUvcSetCur = 0x01;
constexpr uint8_t kUvcGetCur = 0x81;
constexpr uint8_t kUvcGetMin = 0x82;
constexpr uint8_t kUvcGetMax = 0x83;
constexpr uint8_t kUvcGetRes = 0x84;
constexpr uint8_t kUvcGetInfo = 0x86;

// Camera Terminal (CT) control selectors.
constexpr uint8_t kCtAeModeControl = 0x02;
constexpr uint8_t kCtExposureTimeAbsoluteControl = 0x04;
// Processing Unit (PU) control selectors.
constexpr uint8_t kPuGainControl = 0x04;

// CT_AE_MODE_CONTROL bitmask values.
constexpr uint8_t kAeModeManual = 0x01;
constexpr uint8_t kAeModeAuto = 0x02;
constexpr uint8_t kAeModeShutterPriority = 0x04;
constexpr uint8_t kAeModeAperturePriority = 0x08;
constexpr uint8_t kDefaultAeModeResMask = 0x0F;
// UVC GET_INFO capability bit 1 indicates SET_CUR is supported.
constexpr uint8_t kUvcInfoSupportsSetBit = 0x02;

// UVC descriptor field byte offsets and bmControls capability bit indices.
constexpr size_t kUsbInterfaceDescMinBytes = 9;
constexpr size_t kUsbInterfaceNumOffset = 2;
constexpr size_t kUsbInterfaceClassOffset = 5;
constexpr size_t kUsbInterfaceSubclassOffset = 6;
constexpr size_t kUvcCtControlSizeOffset = 14;
constexpr size_t kUvcCtBmControlsOffset = 15;
constexpr uint8_t kUvcCtAeModeBit = 1;
constexpr uint8_t kUvcCtExposureAbsBit = 3;
constexpr size_t kUvcPuControlSizeOffset = 7;
constexpr size_t kUvcPuBmControlsOffset = 8;
constexpr uint8_t kUvcPuGainBit = 9;

// Default hardware limits before querying device GET_MIN/GET_MAX.
constexpr uint32_t kDefaultUvcExpMin100us = 1;
constexpr uint32_t kDefaultUvcExpMax100us = 10000;
constexpr uint16_t kDefaultUvcGainMin = 0;
constexpr uint16_t kDefaultUvcGainMax = 100;

constexpr uint32_t kUsbTimeoutMs = 250;

bool BmControlBitSet(const uint8_t* bm_controls, uint8_t control_size,
                     uint8_t bit_index) noexcept {
  const uint8_t byte_idx = bit_index / 8u;
  const uint8_t bit_mask = static_cast<uint8_t>(1u << (bit_index % 8u));
  if (!bm_controls || byte_idx >= control_size) return false;
  return (bm_controls[byte_idx] & bit_mask) != 0;
}

bool ParseHexSlice(std::string_view hex, uint64_t* out) noexcept {
  if (hex.empty() || hex.size() > 16) return false;
  uint64_t val = 0;
  for (char c : hex) {
    uint64_t d = 0;
    if (c >= '0' && c <= '9') {
      d = static_cast<uint64_t>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      d = static_cast<uint64_t>(10 + (c - 'a'));
    } else if (c >= 'A' && c <= 'F') {
      d = static_cast<uint64_t>(10 + (c - 'A'));
    } else {
      return false;
    }
    val = (val << 4) | d;
  }
  *out = val;
  return true;
}

bool GetCFNumberU32(io_service_t svc, CFStringRef key, uint32_t* out) {
  CFTypeRef ref = IORegistryEntryCreateCFProperty(svc, key, kCFAllocatorDefault, 0);
  if (!ref) return false;
  bool ok = false;
  if (CFGetTypeID(ref) == CFNumberGetTypeID()) {
    int64_t v = 0;
    if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v)) {
      *out = static_cast<uint32_t>(v);
      ok = true;
    }
  }
  CFRelease(ref);
  return ok;
}

std::string GetCFStringProp(io_service_t svc, CFStringRef key) {
  CFTypeRef ref = IORegistryEntryCreateCFProperty(svc, key, kCFAllocatorDefault, 0);
  if (!ref) return "";
  std::string out;
  if (CFGetTypeID(ref) == CFStringGetTypeID()) {
    NSString* ns = (__bridge NSString*)ref;
    if (ns && ns.UTF8String) out = ns.UTF8String;
  }
  CFRelease(ref);
  return out;
}

}  // namespace

UvcDeviceMatch ParseAVFoundationUniqueId(std::string_view unique_id) noexcept {
  UvcDeviceMatch m{};
  if (unique_id.size() < 4) return m;
  if (unique_id[0] != '0' || (unique_id[1] != 'x' && unique_id[1] != 'X')) {
    return m;
  }
  const std::string_view hex = unique_id.substr(2);
  if (hex.size() >= 9 && hex.size() <= 16) {
    uint64_t loc = 0, vid = 0, pid = 0;
    const size_t loc_len = hex.size() - 8;
    if (ParseHexSlice(hex.substr(0, loc_len), &loc) &&
        ParseHexSlice(hex.substr(loc_len, 4), &vid) &&
        ParseHexSlice(hex.substr(loc_len + 4, 4), &pid)) {
      m.location_id = static_cast<uint32_t>(loc);
      m.vendor_id = static_cast<uint16_t>(vid);
      m.product_id = static_cast<uint16_t>(pid);
      m.has_location = true;
      m.has_vid_pid = true;
    }
  } else if (hex.size() == 8) {
    uint64_t loc = 0;
    if (ParseHexSlice(hex, &loc)) {
      m.location_id = static_cast<uint32_t>(loc);
      m.has_location = true;
    }
  }
  return m;
}

UvcDescriptorInfo ParseUvcConfigDescriptor(const uint8_t* ptr,
                                           size_t total) noexcept {
  UvcDescriptorInfo info{};
  if (!ptr || total < 2) return info;

  size_t offset = 0;
  bool in_vc = false;

  while (offset + 2 <= total) {
    const uint8_t len = ptr[offset];
    const uint8_t type = ptr[offset + 1];
    if (len < 2 || offset + len > total) break;

    if (type == kDescTypeInterface && len >= kUsbInterfaceDescMinBytes) {
      const uint8_t if_num = ptr[offset + kUsbInterfaceNumOffset];
      const uint8_t if_class = ptr[offset + kUsbInterfaceClassOffset];
      const uint8_t if_sub = ptr[offset + kUsbInterfaceSubclassOffset];
      if (if_class == kUvcClassVideo && if_sub == kUvcSubClassVideoControl) {
        info.vc_interface = if_num;
        info.has_vc_interface = true;
        in_vc = true;
      } else {
        in_vc = false;
      }
    } else if (in_vc && type == kDescTypeCsInterface && len >= 4) {
      const uint8_t subtype = ptr[offset + 2];
      if (subtype == kVcSubtypeInputTerminal && len >= 6) {
        const uint8_t term_id = ptr[offset + 3];
        const uint16_t term_type =
            static_cast<uint16_t>(ptr[offset + 4]) |
            (static_cast<uint16_t>(ptr[offset + 5]) << 8);
        if (term_type == kIttCamera) {
          info.ct_unit_id = term_id;
          info.has_ct = true;
          // UVC 1.1/1.5 Table 3-6 (Camera Terminal Descriptor):
          //   offset 14 = bControlSize, offset 15..15+bControlSize-1 = bmControls
          //   D1 (bit 1) = Auto-Exposure Mode, D3 (bit 3) = Exposure Time (Absolute).
          if (len >= kUvcCtBmControlsOffset) {
            const uint8_t ctrl_sz = ptr[offset + kUvcCtControlSizeOffset];
            if (kUvcCtBmControlsOffset + ctrl_sz <= len) {
              const uint8_t* bm = ptr + offset + kUvcCtBmControlsOffset;
              info.ct_ae_mode_advertised =
                  BmControlBitSet(bm, ctrl_sz, kUvcCtAeModeBit);
              info.ct_exposure_abs_advertised =
                  BmControlBitSet(bm, ctrl_sz, kUvcCtExposureAbsBit);
            }
          }
        }
      } else if (subtype == kVcSubtypeProcessingUnit && len >= 4) {
        info.pu_unit_id = ptr[offset + 3];
        info.has_pu = true;
        // UVC 1.1/1.5 Table 3-8 (Processing Unit Descriptor):
        //   offset 7 = bControlSize, offset 8..8+bControlSize-1 = bmControls
        //   D9 (bit 9 = byte[1] & 0x02) = Gain.
        if (len >= kUvcPuBmControlsOffset) {
          const uint8_t ctrl_sz = ptr[offset + kUvcPuControlSizeOffset];
          if (kUvcPuBmControlsOffset + ctrl_sz <= len) {
            const uint8_t* bm = ptr + offset + kUvcPuBmControlsOffset;
            info.pu_gain_advertised = BmControlBitSet(bm, ctrl_sz, kUvcPuGainBit);
          }
        }
      }
    }
    offset += len;
  }
  return info;
}

std::string FormatUvcCapabilitiesNotes(const ControlCapabilities& caps) {
  char buf[256];
  if (caps.manual_exposure_supported && caps.manual_gain_supported) {
    std::snprintf(
        buf, sizeof(buf),
        "Direct macOS IOKit UVC CT/PU controls active (manual exposure "
        "%.1f-%.1f ms & gain %.0f-%.0f supported).",
        caps.min_exposure_ms, caps.max_exposure_ms, caps.min_gain,
        caps.max_gain);
    return buf;
  }
  if (caps.manual_exposure_supported) {
    std::snprintf(
        buf, sizeof(buf),
        "Direct macOS IOKit UVC CT controls active (manual exposure "
        "%.1f-%.1f ms supported; gain not advertised by camera PU).",
        caps.min_exposure_ms, caps.max_exposure_ms);
    return buf;
  }
  if (caps.manual_gain_supported) {
    std::snprintf(
        buf, sizeof(buf),
        "Direct macOS IOKit UVC PU controls active (manual gain %.0f-%.0f "
        "supported; exposure remains automatic).",
        caps.min_gain, caps.max_gain);
    return buf;
  }
  return "UVC device does not advertise writable exposure or gain controls; "
         "controls remain automatic.";
}

struct MacUvcController::Impl {
  IOUSBDeviceInterface320** dev{nullptr};
  UvcDescriptorInfo desc{};

  bool ae_mode_supported{false};
  uint8_t ae_mode_res_mask{kDefaultAeModeResMask};
  bool exposure_supported{false};
  uint32_t exp_min_100us{kDefaultUvcExpMin100us};
  uint32_t exp_max_100us{kDefaultUvcExpMax100us};

  bool gain_supported{false};
  uint16_t gain_min{kDefaultUvcGainMin};
  uint16_t gain_max{kDefaultUvcGainMax};

  bool last_manual_gain_set{false};
  mutable bool device_gone{false};
  // Short cooldown after transient EP0 timeout/abort so remaining transfers in
  // the same control batch fast-fail without permanently disabling UVC controls.
  static constexpr int64_t kUvcTransientBackoffNs = 500LL * kNsPerMs;
  mutable int64_t transient_backoff_until_ns{0};

  bool UvcRequest(bool is_get, uint8_t b_request, uint8_t unit_id,
                  uint8_t control_selector, void* data, uint16_t length) const {
    if (!dev || device_gone || !desc.has_vc_interface || !data || length == 0) {
      return false;
    }
    const int64_t now_ns = steady_now_ns();
    if (transient_backoff_until_ns > 0 && now_ns < transient_backoff_until_ns) {
      return false;
    }
    IOUSBDevRequestTO req{};
    req.bmRequestType =
        is_get ? kReqTypeClassInterfaceIn : kReqTypeClassInterfaceOut;
    req.bRequest = b_request;
    req.wValue = static_cast<uint16_t>(control_selector) << 8;
    req.wIndex = (static_cast<uint16_t>(unit_id) << 8) | desc.vc_interface;
    req.wLength = length;
    req.pData = data;
    req.noDataTimeout = kUsbTimeoutMs;
    req.completionTimeout = kUsbTimeoutMs;
    const IOReturn kr = (*dev)->DeviceRequestTO(dev, &req);
    if (kr == kIOReturnNoDevice) {
      // Permanently detached IOKit USB handle: fast-fail all further transfers.
      device_gone = true;
    } else if (kr == kIOReturnNotResponding || kr == kIOReturnAborted) {
      // Transient firmware/pipe stall: fast-fail remaining transfers in this
      // batch without permanently disabling controls after recovery.
      transient_backoff_until_ns = steady_now_ns() + kUvcTransientBackoffNs;
    } else if (kr == kIOReturnSuccess) {
      transient_backoff_until_ns = 0;
    }
    return kr == kIOReturnSuccess;
  }

  void ParseConfigDescriptors() {
    if (!dev) return;
    IOUSBConfigurationDescriptorPtr cfg = nullptr;
    if ((*dev)->GetConfigurationDescriptorPtr(dev, 0, &cfg) != kIOReturnSuccess ||
        !cfg) {
      return;
    }
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(cfg);
    const size_t total =
        static_cast<size_t>(NSSwapLittleShortToHost(cfg->wTotalLength));
    desc = ParseUvcConfigDescriptor(ptr, total);
  }

  void ProbeControls() {
    if (!desc.has_vc_interface) return;

    // 1. Camera Terminal AE mode control (ONLY if advertised in bmControls).
    if (desc.has_ct && desc.ct_ae_mode_advertised) {
      uint8_t ae_info = 0;
      if (UvcRequest(true, kUvcGetInfo, desc.ct_unit_id, kCtAeModeControl,
                     &ae_info, 1) &&
          (ae_info & kUvcInfoSupportsSetBit) != 0) {
        ae_mode_supported = true;
        // Read supported AE mode bitmask (GET_RES) so SetAutoExposure picks a
        // firmware-supported mode without causing EP0 pipe stalls.
        uint8_t res_mask = 0;
        if (UvcRequest(true, kUvcGetRes, desc.ct_unit_id, kCtAeModeControl,
                       &res_mask, 1) &&
            res_mask != 0) {
          ae_mode_res_mask = res_mask;
        }
      }
    }

    // 2. Camera Terminal absolute exposure time (4-byte LE in 100 us units,
    // ONLY if advertised in bmControls).
    if (desc.has_ct && desc.ct_exposure_abs_advertised) {
      uint8_t exp_info = 0;
      if (UvcRequest(true, kUvcGetInfo, desc.ct_unit_id,
                     kCtExposureTimeAbsoluteControl, &exp_info, 1) &&
          (exp_info & kUvcInfoSupportsSetBit) != 0) {
        uint32_t min_le = 0, max_le = 0;
        if (UvcRequest(true, kUvcGetMin, desc.ct_unit_id,
                       kCtExposureTimeAbsoluteControl, &min_le, 4) &&
            UvcRequest(true, kUvcGetMax, desc.ct_unit_id,
                       kCtExposureTimeAbsoluteControl, &max_le, 4)) {
          const uint32_t mn = NSSwapLittleIntToHost(min_le);
          const uint32_t mx = NSSwapLittleIntToHost(max_le);
          if (mx > mn && mx > 0) {
            exp_min_100us = std::max<uint32_t>(1u, mn);
            exp_max_100us = mx;
            exposure_supported = true;
          }
        }
      }
    }

    // 3. Processing Unit gain control (2-byte LE, ONLY if bit 9 of PU
    // bmControls is set; sending GET_INFO on an unsupported PU control stalls
    // USB EP0 with 0xe0005000 and can crash live UVC streams!).
    if (desc.has_pu && desc.pu_gain_advertised) {
      uint8_t gain_info = 0;
      if (UvcRequest(true, kUvcGetInfo, desc.pu_unit_id, kPuGainControl,
                     &gain_info, 1) &&
          (gain_info & kUvcInfoSupportsSetBit) != 0) {
        uint16_t min_le = 0, max_le = 0;
        if (UvcRequest(true, kUvcGetMin, desc.pu_unit_id, kPuGainControl,
                       &min_le, 2) &&
            UvcRequest(true, kUvcGetMax, desc.pu_unit_id, kPuGainControl,
                       &max_le, 2)) {
          const uint16_t mn = NSSwapLittleShortToHost(min_le);
          const uint16_t mx = NSSwapLittleShortToHost(max_le);
          if (mx > mn) {
            gain_min = mn;
            gain_max = mx;
            gain_supported = true;
          }
        }
      }
    }
  }
};

MacUvcController::~MacUvcController() { Close(); }

bool MacUvcController::OpenForUniqueId(std::string_view avf_unique_id) {
  Close();
  const UvcDeviceMatch target = ParseAVFoundationUniqueId(avf_unique_id);
  if (!target.has_location && !target.has_vid_pid) {
    return false;
  }

  CFMutableDictionaryRef matching = IOServiceMatching(kIOUSBDeviceClassName);
  if (!matching) return false;

  io_iterator_t iter = IO_OBJECT_NULL;
  // Mach port 0 == kIOMainPortDefault / kIOMasterPortDefault across macOS SDKs.
  if (IOServiceGetMatchingServices(0, matching, &iter) != KERN_SUCCESS) {
    return false;
  }

  io_service_t matched_svc = IO_OBJECT_NULL;
  io_service_t fallback_vid_pid_svc = IO_OBJECT_NULL;

  io_service_t svc = IO_OBJECT_NULL;
  while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
    uint32_t loc = 0, vid = 0, pid = 0;
    const bool has_loc = GetCFNumberU32(svc, CFSTR(kUSBDevicePropertyLocationID), &loc);
    const bool has_vid = GetCFNumberU32(svc, CFSTR(kUSBVendorID), &vid);
    const bool has_pid = GetCFNumberU32(svc, CFSTR(kUSBProductID), &pid);

    const bool loc_eq = target.has_location && has_loc && (loc == target.location_id);
    const bool vp_eq = target.has_vid_pid && has_vid && has_pid &&
                       (vid == target.vendor_id) && (pid == target.product_id);

    if (loc_eq && (!target.has_vid_pid || vp_eq)) {
      matched_svc = svc;
      break;
    }
    if (vp_eq && !target.has_location && fallback_vid_pid_svc == IO_OBJECT_NULL) {
      fallback_vid_pid_svc = svc;
      continue;
    }
    IOObjectRelease(svc);
  }
  IOObjectRelease(iter);

  if (matched_svc == IO_OBJECT_NULL) {
    matched_svc = fallback_vid_pid_svc;
    fallback_vid_pid_svc = IO_OBJECT_NULL;
  }
  if (fallback_vid_pid_svc != IO_OBJECT_NULL) {
    IOObjectRelease(fallback_vid_pid_svc);
  }
  if (matched_svc == IO_OBJECT_NULL) {
    return false;
  }

  uint32_t loc = 0;
  if (GetCFNumberU32(matched_svc, CFSTR(kUSBDevicePropertyLocationID), &loc)) {
    location_id_ = loc;
  }
  usb_serial_ = GetCFStringProp(matched_svc, CFSTR(kUSBSerialNumberString));

  IOCFPlugInInterface** plugin = nullptr;
  SInt32 score = 0;
  const kern_return_t kr = IOCreatePlugInInterfaceForService(
      matched_svc, kIOUSBDeviceUserClientTypeID, kIOCFPlugInInterfaceID,
      &plugin, &score);
  IOObjectRelease(matched_svc);
  if (kr != KERN_SUCCESS || !plugin) {
    return false;
  }

  IOUSBDeviceInterface320** dev = nullptr;
  const HRESULT hr = (*plugin)->QueryInterface(
      plugin, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID320),
      reinterpret_cast<LPVOID*>(&dev));
  (*plugin)->Release(plugin);
  if (hr != S_OK || !dev) {
    return false;
  }

  impl_ = new Impl();
  impl_->dev = dev;
  impl_->ParseConfigDescriptors();
  impl_->ProbeControls();

  if (!impl_->desc.has_vc_interface ||
      (!impl_->exposure_supported && !impl_->gain_supported)) {
    Close();
    return false;
  }

  open_ = true;
  return true;
}

void MacUvcController::Close() {
  open_ = false;
  if (impl_) {
    if (impl_->dev) {
      (*impl_->dev)->Release(impl_->dev);
      impl_->dev = nullptr;
    }
    delete impl_;
    impl_ = nullptr;
  }
  location_id_ = 0;
  usb_serial_.clear();
}

ControlCapabilities MacUvcController::QueryCapabilities() const {
  ControlCapabilities caps;
  if (!open_ || !impl_) {
    caps.manual_exposure_supported = false;
    caps.manual_gain_supported = false;
    caps.notes =
        "Manual exposure/gain unavailable: camera is not a controllable UVC "
        "USB device (e.g. built-in Apple ISP or Continuity Camera).";
    return caps;
  }
  caps.manual_exposure_supported = impl_->exposure_supported;
  caps.manual_gain_supported = impl_->gain_supported;
  if (impl_->exposure_supported) {
    caps.min_exposure_ms =
        static_cast<double>(impl_->exp_min_100us) / kUvcExposureUnitsPerMs;
    caps.max_exposure_ms =
        static_cast<double>(impl_->exp_max_100us) / kUvcExposureUnitsPerMs;
  }
  if (impl_->gain_supported) {
    caps.min_gain = static_cast<double>(impl_->gain_min);
    caps.max_gain = static_cast<double>(impl_->gain_max);
  }
  caps.notes = FormatUvcCapabilitiesNotes(caps);
  return caps;
}

bool MacUvcController::SetAutoExposure(bool enable) {
  if (!open_ || !impl_ || !impl_->ae_mode_supported) return false;
  const uint8_t mask = impl_->ae_mode_res_mask;
  if (enable) {
    if ((mask & kAeModeAperturePriority) != 0) {
      uint8_t mode = kAeModeAperturePriority;
      if (impl_->UvcRequest(false, kUvcSetCur, impl_->desc.ct_unit_id,
                            kCtAeModeControl, &mode, 1)) {
        return true;
      }
    }
    if ((mask & kAeModeAuto) != 0) {
      uint8_t mode = kAeModeAuto;
      return impl_->UvcRequest(false, kUvcSetCur, impl_->desc.ct_unit_id,
                               kCtAeModeControl, &mode, 1);
    }
    return false;
  }
  if ((mask & kAeModeManual) != 0) {
    uint8_t mode = kAeModeManual;
    if (impl_->UvcRequest(false, kUvcSetCur, impl_->desc.ct_unit_id,
                          kCtAeModeControl, &mode, 1)) {
      return true;
    }
  }
  if ((mask & kAeModeShutterPriority) != 0) {
    uint8_t mode = kAeModeShutterPriority;
    return impl_->UvcRequest(false, kUvcSetCur, impl_->desc.ct_unit_id,
                             kCtAeModeControl, &mode, 1);
  }
  return false;
}

bool MacUvcController::SetExposureMs(double exposure_ms) {
  if (!open_ || !impl_ || !impl_->exposure_supported) return false;
  if (!std::isfinite(exposure_ms) || exposure_ms <= 0.0) return false;
  SetAutoExposure(false);
  const double clamped_ticks = std::clamp(
      exposure_ms * kUvcExposureUnitsPerMs,
      static_cast<double>(impl_->exp_min_100us),
      static_cast<double>(impl_->exp_max_100us));
  const uint32_t clamped = static_cast<uint32_t>(std::clamp<long>(
      std::lround(clamped_ticks), static_cast<long>(impl_->exp_min_100us),
      static_cast<long>(impl_->exp_max_100us)));
  uint32_t val_le = NSSwapHostIntToLittle(clamped);
  return impl_->UvcRequest(false, kUvcSetCur, impl_->desc.ct_unit_id,
                           kCtExposureTimeAbsoluteControl, &val_le, 4);
}

bool MacUvcController::SetGain(double gain, bool auto_gain) {
  if (!open_ || !impl_ || !impl_->gain_supported) return false;
  if (auto_gain) {
    // Standard UVC Processing Unit Gain (0x04) has no independent auto-gain
    // selector; fail closed rather than claiming auto-gain was enabled while
    // leaving manual gain unchanged.
    return false;
  }
  if (!std::isfinite(gain)) return false;
  impl_->last_manual_gain_set = true;
  const double clamped_gain = std::clamp(
      gain, static_cast<double>(impl_->gain_min),
      static_cast<double>(impl_->gain_max));
  const uint16_t clamped = static_cast<uint16_t>(std::clamp<long>(
      std::lround(clamped_gain), static_cast<long>(impl_->gain_min),
      static_cast<long>(impl_->gain_max)));
  uint16_t val_le = NSSwapHostShortToLittle(clamped);
  return impl_->UvcRequest(false, kUvcSetCur, impl_->desc.pu_unit_id,
                           kPuGainControl, &val_le, 2);
}

bool MacUvcController::ReadActualControls(CameraControls* actual_out) const {
  if (!open_ || !impl_ || !actual_out) return false;
  bool any_ok = false;

  if (impl_->ae_mode_supported) {
    uint8_t mode = 0;
    if (impl_->UvcRequest(true, kUvcGetCur, impl_->desc.ct_unit_id,
                          kCtAeModeControl, &mode, 1)) {
      actual_out->auto_exposure =
          (mode == kAeModeAuto || mode == kAeModeAperturePriority);
      any_ok = true;
    }
  } else {
    actual_out->auto_exposure = !impl_->exposure_supported;
  }

  if (impl_->exposure_supported) {
    uint32_t val_le = 0;
    if (impl_->UvcRequest(true, kUvcGetCur, impl_->desc.ct_unit_id,
                          kCtExposureTimeAbsoluteControl, &val_le, 4)) {
      actual_out->exposure_ms =
          static_cast<double>(NSSwapLittleIntToHost(val_le)) /
          kUvcExposureUnitsPerMs;
      any_ok = true;
    }
  } else {
    actual_out->auto_exposure = true;
  }

  if (impl_->gain_supported) {
    uint16_t val_le = 0;
    if (impl_->UvcRequest(true, kUvcGetCur, impl_->desc.pu_unit_id,
                          kPuGainControl, &val_le, 2)) {
      actual_out->gain = static_cast<double>(NSSwapLittleShortToHost(val_le));
      // UVC PU Gain has no independent auto-gain mode; readback is manual.
      actual_out->auto_gain = false;
      any_ok = true;
    }
  } else {
    actual_out->auto_gain = true;
    actual_out->gain = 0.0;
  }
  return any_ok;
}

}  // namespace vision
