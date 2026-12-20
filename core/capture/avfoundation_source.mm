#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "core/capture/camera_factory.hpp"
#include "core/capture/uvc_macos.hpp"
#include "core/time.hpp"

@interface VisionAVFDelegate
    : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, assign) void* owner;
@end

namespace vision {
namespace {

constexpr char kCaptureQueueSpecificKey = 0;

// Mode enumeration & AVFoundation format scoring constants.
constexpr std::array<double, 6> kCandidateFpsModes = {15.0, 30.0,  60.0,
                                                      90.0, 100.0, 120.0};
constexpr double kFpsRangeMargin = 0.5;
constexpr double kFpsTenthsScale = 10.0;
constexpr double kFpsBoundaryEps = 1e-3;
constexpr CMTimeScale kDefaultCmTimeScale = 1'000'000;
// Pixel-rate threshold (720p @ 15 FPS) above which MJPG/mono is preferred over
// 2-byte/px YUYV/UYVY to avoid saturating a shared USB 2.0 hub.
constexpr double kHighBandwidthPixelRate = 1280.0 * 720.0 * 15.0;
constexpr double kUncompressedYuvFormatPenalty = 0.25;
constexpr double kModeScoreDimWeight = 100.0;
constexpr double kModeScoreFpsWeight = 10.0;
constexpr double kModeScoreRangeSpanTieWeight = 1e-4;

// TCC camera authorization prompt timeout and supervisor/watchdog timers.
constexpr int64_t kCameraAuthPromptTimeoutS = 2;
constexpr double kMaxHardwareTimestampAgeS = kStaleFrameThresholdMs / kMsPerS;
constexpr int kReconnectInitialBackoffMs = 250;
constexpr int kReconnectMaxBackoffMs = 2000;
constexpr int kWatchdogTickIntervalMs = 500;
constexpr int kReconfigureWaitPollMs = 25;
constexpr double kFallbackWatchdogFps = 30.0;
constexpr double kStallExposureMultiplier = 4.0;
constexpr double kStallFrameBudgetCount = 5.0;
constexpr double kStallInitialFrameLimitMs = 4000.0;
constexpr double kStallActiveStreamLimitMs = 3000.0;

NSArray<AVCaptureDeviceType>* VideoDeviceTypes() {
  NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray
      arrayWithObjects:AVCaptureDeviceTypeBuiltInWideAngleCamera, nil];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && \
    __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
  if (@available(macOS 14.0, *)) {
    [types addObject:AVCaptureDeviceTypeExternal];
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    [types addObject:AVCaptureDeviceTypeExternalUnknown];
#pragma clang diagnostic pop
  }
#else
  [types addObject:AVCaptureDeviceTypeExternalUnknown];
#endif
  return types;
}

std::string DeriveUsbPortLabel(AVCaptureDevice* dev) {
  if (!dev || !dev.uniqueID) return "";
  const std::string uid = dev.uniqueID.UTF8String;
  const auto match = ParseAVFoundationUniqueId(uid);
  if (match.has_location) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "macOS-USB-0x%08x", match.location_id);
    return buf;
  }
  return uid;
}

std::vector<CameraMode> EnumerateDeviceModes(AVCaptureDevice* dev) {
  std::vector<CameraMode> modes;
  if (!dev) return modes;
  // Deduplicate by (width, height, fps_tenths).
  std::set<std::tuple<uint32_t, uint32_t, int>> seen;
  for (AVCaptureDeviceFormat* fmt in dev.formats) {
    CMVideoDimensions dims =
        CMVideoFormatDescriptionGetDimensions(fmt.formatDescription);
    if (dims.width <= 0 || dims.height <= 0) continue;
    const uint32_t w = static_cast<uint32_t>(dims.width);
    const uint32_t h = static_cast<uint32_t>(dims.height);
    for (AVFrameRateRange* range in fmt.videoSupportedFrameRateRanges) {
      const double min_r = range.minFrameRate;
      const double max_r = range.maxFrameRate;
      std::vector<double> candidates(kCandidateFpsModes.begin(),
                                     kCandidateFpsModes.end());
      candidates.push_back(std::round(max_r));
      for (double fps : candidates) {
        if (!(fps > 0.0)) continue;
        if (fps < min_r - kFpsRangeMargin || fps > max_r + kFpsRangeMargin) {
          continue;
        }
        const double clamped = std::clamp(fps, min_r, max_r);
        const int key_fps =
            static_cast<int>(std::lround(clamped * kFpsTenthsScale));
        if (seen.insert({w, h, key_fps}).second) {
          modes.push_back(
              CameraMode{w, h,
                         std::round(clamped * kFpsTenthsScale) / kFpsTenthsScale,
                         PixelFormat::kGray8});
        }
      }
    }
  }
  std::sort(modes.begin(), modes.end(),
            [](const CameraMode& a, const CameraMode& b) {
              if (a.width != b.width) return a.width > b.width;
              if (a.height != b.height) return a.height > b.height;
              return a.fps > b.fps;
            });
  return modes;
}

CMTime SafeFrameDurationForRange(double req_fps, AVFrameRateRange* range) {
  if (!range) return kCMTimeInvalid;
  const CMTime min_dur = range.minFrameDuration;
  const CMTime max_dur = range.maxFrameDuration;
  if (!CMTIME_IS_NUMERIC(min_dur) || !CMTIME_IS_NUMERIC(max_dur)) {
    return kCMTimeInvalid;
  }
  if (!std::isfinite(req_fps) || req_fps >= range.maxFrameRate - kFpsBoundaryEps) {
    return min_dur;
  }
  if (req_fps <= range.minFrameRate + kFpsBoundaryEps) {
    return max_dur;
  }
  const CMTimeScale scale =
      (min_dur.timescale > 0) ? min_dur.timescale : kDefaultCmTimeScale;
  // Round UP so duration is never shorter than minFrameDuration (which would
  // exceed maxFrameRate and throw NSInvalidArgumentException in AVFoundation).
  const CMTimeValue val = std::max<CMTimeValue>(
      1, static_cast<CMTimeValue>(
             std::ceil(static_cast<double>(scale) / req_fps)));
  CMTime dur = CMTimeMake(val, scale);
  dur = CMTimeMaximum(dur, min_dur);
  dur = CMTimeMinimum(dur, max_dur);
  return dur;
}

// Safely assigns both activeVideoMinFrameDuration and
// activeVideoMaxFrameDuration on a locked AVCaptureDevice regardless of whether
// the new duration is shorter (faster FPS) or longer (slower FPS) than the
// current bounds. AVFoundation enforces min <= max on every setter call, so
// slowing down (e.g. 120 -> 30 fps) must raise max BEFORE raising min.
void ApplyDeviceFrameDurationLocked(AVCaptureDevice* dev, CMTime dur) {
  if (!dev || !CMTIME_IS_NUMERIC(dur) || dur.value <= 0) return;
  const CMTime cur_max = dev.activeVideoMaxFrameDuration;
  const bool slowing_down =
      CMTIME_IS_NUMERIC(cur_max) && CMTimeCompare(dur, cur_max) > 0;
  auto set_max_then_min = [&]() {
    dev.activeVideoMaxFrameDuration = dur;
    dev.activeVideoMinFrameDuration = dur;
  };
  auto set_min_then_max = [&]() {
    dev.activeVideoMinFrameDuration = dur;
    dev.activeVideoMaxFrameDuration = dur;
  };
  @try {
    if (slowing_down) {
      set_max_then_min();
    } else {
      set_min_then_max();
    }
  } @catch (NSException*) {
    @try {
      if (slowing_down) {
        set_min_then_max();
      } else {
        set_max_then_min();
      }
    } @catch (NSException*) {
      // Some virtual/Continuity cameras disallow overriding frame duration
      // even after activeFormat selection; keep activeFormat.
    }
  }
}

CameraFault ClassifyAVFError(NSError* err) {
  if (!err) return CameraFault::kOpenFailed;
  if ([err.domain isEqualToString:AVFoundationErrorDomain]) {
    switch (err.code) {
      case AVErrorApplicationIsNotAuthorizedToUseDevice:
        return CameraFault::kPermissionDenied;
      case AVErrorDeviceAlreadyUsedByAnotherSession:
      case AVErrorDeviceInUseByAnotherApplication:
        return CameraFault::kDeviceInUse;
      case AVErrorDeviceNotConnected:
        return CameraFault::kBusDropped;
      default:
        break;
    }
  }
  return CameraFault::kOpenFailed;
}

OSType SelectBestPixelFormat(AVCaptureVideoDataOutput* output,
                             PixelFormat requested_fmt,
                             PixelFormat* effective_fmt_out) {
  NSArray<NSNumber*>* avail = output.availableVideoCVPixelFormatTypes;
  auto supports = [&](OSType t) -> bool {
    return avail && [avail containsObject:@(t)];
  };
  if (requested_fmt != PixelFormat::kGray8) {
    // Color capture requested (e.g. ColorBlobStage or ML object detection):
    // preserve chroma via YUYV when explicitly requested, otherwise 32BGRA.
    if (requested_fmt == PixelFormat::kYuyv &&
        supports(kCVPixelFormatType_422YpCbCr8_yuvs)) {
      *effective_fmt_out = PixelFormat::kYuyv;
      return kCVPixelFormatType_422YpCbCr8_yuvs;
    }
    if (supports(kCVPixelFormatType_32BGRA)) {
      *effective_fmt_out = PixelFormat::kBgra8;
      return kCVPixelFormatType_32BGRA;
    }
    if (supports(kCVPixelFormatType_422YpCbCr8_yuvs)) {
      *effective_fmt_out = PixelFormat::kYuyv;
      return kCVPixelFormatType_422YpCbCr8_yuvs;
    }
  }
  // Prefer native 8-bit monochrome (OV9281 L008), then 420 planar luma,
  // then packed YUV (YUYV/UYVY), then BGRA.
  if (supports(kCVPixelFormatType_OneComponent8)) {
    *effective_fmt_out = PixelFormat::kGray8;
    return kCVPixelFormatType_OneComponent8;
  }
  if (supports(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)) {
    *effective_fmt_out = PixelFormat::kGray8;
    return kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
  }
  if (supports(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)) {
    *effective_fmt_out = PixelFormat::kGray8;
    return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
  }
  if (supports(kCVPixelFormatType_422YpCbCr8_yuvs)) {
    // Extracted to Gray8 inside OnSampleBuffer when kGray8 is requested.
    *effective_fmt_out = PixelFormat::kGray8;
    return kCVPixelFormatType_422YpCbCr8_yuvs;
  }
  if (supports(kCVPixelFormatType_422YpCbCr8)) {
    // Extracted to Gray8 inside OnSampleBuffer.
    *effective_fmt_out = PixelFormat::kGray8;
    return kCVPixelFormatType_422YpCbCr8;
  }
  *effective_fmt_out = PixelFormat::kBgra8;
  return kCVPixelFormatType_32BGRA;
}

struct PendingConnEvent {
  ConnectionState state;
  std::string message;
};

class AVFoundationCameraSource final : public CameraSource {
 public:
  explicit AVFoundationCameraSource(CameraSourceConfig config)
      : config_(std::move(config)),
        requested_mode_{config_.width, config_.height, config_.fps,
                        config_.format},
        negotiated_mode_{requested_mode_},
        requested_controls_(config_.controls),
        actual_controls_(config_.controls) {
    capabilities_.manual_exposure_supported = false;
    capabilities_.manual_gain_supported = false;
    capabilities_.notes =
        "Waiting for camera open to probe macOS IOKit UVC controls.";
    actual_controls_.auto_exposure = true;
    actual_controls_.auto_gain = true;
  }

  ~AVFoundationCameraSource() override { Stop(); }

  uint32_t camera_id() const override { return config_.camera_id; }
  std::string device_id() const override { return config_.device_path; }
  std::string name() const override { return config_.name; }
  std::string stable_key() const override {
    std::lock_guard lock(mutex_);
    if (!resolved_stable_key_.empty()) return resolved_stable_key_;
    if (!config_.stable_key.empty()) return config_.stable_key;
    return config_.device_path;
  }
  std::string usb_port() const override {
    std::lock_guard lock(mutex_);
    if (!resolved_usb_port_.empty()) return resolved_usb_port_;
    return config_.usb_port;
  }

  std::vector<CameraMode> SupportedModes() const override {
    {
      std::lock_guard lock(mutex_);
      if (!cached_supported_modes_.empty()) {
        return cached_supported_modes_;
      }
    }
    @autoreleasepool {
      AVCaptureDevice* dev = FindDevice(ResolveSearchId());
      return EnumerateDeviceModes(dev);
    }
  }

  CameraMode CurrentMode() const override { return NegotiatedMode(); }

  CameraMode RequestedMode() const override {
    std::lock_guard lock(mutex_);
    return requested_mode_;
  }

  CameraMode NegotiatedMode() const override {
    std::lock_guard lock(mutex_);
    return negotiated_mode_;
  }

  bool SetMode(const CameraMode& mode) override {
    std::optional<PendingConnEvent> conn_event;
    bool ok = true;
    {
      std::lock_guard life_lock(lifecycle_mu_);
      bool active_session = false;
      {
        std::lock_guard lock(mutex_);
        requested_mode_ = mode;
        active_session = (session_ != nil);
      }
      if (active_session) {
        // Stop, reconfigure, and restart cleanly rather than mutating
        // activeFormat while startRunning is active (which can stall UVC
        // streams for 5-8s).
        reconfiguring_.store(true, std::memory_order_release);
        TeardownSessionLocked();
        ok = StartSessionOnceLocked(&conn_event);
        reconfiguring_.store(false, std::memory_order_release);
        {
          std::lock_guard lk(monitor_mu_);
          monitor_cv_.notify_all();
        }
      }
    }
    if (conn_event.has_value()) {
      NotifyConn(conn_event->state, conn_event->message);
    }
    return ok;
  }

  CameraControls GetControls() const override {
    std::lock_guard lock(mutex_);
    return requested_controls_;
  }

  bool SetControls(const CameraControls& controls) override {
    std::lock_guard life_lock(lifecycle_mu_);
    AVCaptureDevice* dev = nil;
    {
      std::lock_guard lock(mutex_);
      requested_controls_ = controls;
      dev = device_;
    }
    bool ok = true;
    @autoreleasepool {
      ok = ApplyControls(dev, controls);
    }
    return ok;
  }

  ControlCapabilities GetControlCapabilities() const override {
    std::lock_guard lock(mutex_);
    return capabilities_;
  }

  ControlReadback GetActualControls() const override {
    std::lock_guard lock(mutex_);
    ControlReadback rb;
    rb.requested = requested_controls_;
    rb.actual = actual_controls_;
    rb.actual.blur_capped_ae = requested_controls_.blur_capped_ae;
    rb.actual.max_auto_exposure_ms = requested_controls_.max_auto_exposure_ms;

    if (!requested_controls_.auto_exposure) {
      if (!capabilities_.manual_exposure_supported ||
          uvc_exposure_apply_failed_) {
        rb.exposure_mismatch = true;
      } else {
        const double tol =
            ExposureReadbackToleranceMs(requested_controls_.exposure_ms);
        rb.exposure_mismatch =
            actual_controls_.auto_exposure ||
            (std::abs(actual_controls_.exposure_ms -
                      requested_controls_.exposure_ms) > tol);
      }
    } else if (uvc_exposure_apply_failed_) {
      rb.exposure_mismatch = true;
    }
    if (!requested_controls_.auto_gain) {
      if (!capabilities_.manual_gain_supported || uvc_gain_apply_failed_) {
        rb.gain_mismatch = true;
      } else {
        rb.gain_mismatch =
            actual_controls_.auto_gain ||
            (std::abs(actual_controls_.gain - requested_controls_.gain) >
             kGainReadbackAbsTol);
      }
    } else if (capabilities_.manual_gain_supported &&
               !actual_controls_.auto_gain) {
      // UVC PU Gain has no independent auto-gain; manual gain remains active.
      rb.gain_mismatch = true;
    } else if (uvc_gain_apply_failed_) {
      rb.gain_mismatch = true;
    }

    if (rb.exposure_mismatch && !capabilities_.manual_exposure_supported) {
      rb.warning =
          "Manual exposure is unsupported on this camera (non-UVC / AVFoundation "
          "limitation); camera remains in auto-exposure.";
    } else if (rb.exposure_mismatch) {
      rb.warning =
          "Actual UVC exposure differs from requested setting (clamped or "
          "rejected by camera firmware).";
    } else if (rb.gain_mismatch && requested_controls_.auto_gain &&
               !actual_controls_.auto_gain) {
      rb.warning =
          "Auto-gain is unsupported independently by this UVC camera; gain "
          "remains at manual value.";
    } else if (rb.gain_mismatch) {
      rb.warning =
          "Actual gain differs from requested setting or manual gain is "
          "unsupported.";
    }
    return rb;
  }

  void SetFrameCallback(FrameCallback callback) override {
    std::lock_guard lock(mutex_);
    frame_cb_ = std::move(callback);
  }

  void SetConnectionCallback(ConnectionCallback callback) override {
    std::lock_guard lock(mutex_);
    conn_cb_ = std::move(callback);
  }

  CameraFault fault() const override {
    std::lock_guard lock(mutex_);
    return fault_;
  }

  std::string fault_message() const override {
    std::lock_guard lock(mutex_);
    return fault_message_;
  }

  ClockDomain clock_domain() const override {
    return ClockDomain::kHostMonotonic;
  }

  bool Start() override {
    std::optional<PendingConnEvent> conn_event;
    bool ok = false;
    {
      std::lock_guard ss_lock(start_stop_mu_);
      if (running_.exchange(true, std::memory_order_acq_rel)) return true;
      // Reap any monitor thread that previously exited on permanent fault
      // (e.g., kPermissionDenied) so StartMonitorThread() spawns a fresh one.
      if (monitor_thread_.joinable()) {
        monitor_thread_.join();
      }
      want_running_.store(true, std::memory_order_release);
      hotplug_notified_.store(false, std::memory_order_release);
      RegisterHotplugObserver();
      {
        starting_.store(true, std::memory_order_release);
        struct StartingResetGuard {
          std::atomic<bool>& flag;
          ~StartingResetGuard() { flag.store(false, std::memory_order_release); }
        } guard{starting_};
        std::lock_guard life_lock(lifecycle_mu_);
        ok = StartSessionOnceLocked(&conn_event);
      }
      if (ok || fault() == CameraFault::kBusDropped) {
        // Keep supervisor thread running for both stall watchdog (silent USB
        // freeze/bounce recovery) and bus-drop auto-reconnect.
        StartMonitorThread();
      } else {
        want_running_.store(false, std::memory_order_release);
        running_.store(false, std::memory_order_release);
        UnregisterHotplugObserver();
      }
    }
    if (conn_event.has_value()) {
      NotifyConn(conn_event->state, conn_event->message);
    }
    return ok;
  }

  void Stop() override {
    bool did_stop = false;
    {
      std::lock_guard ss_lock(start_stop_mu_);
      want_running_.store(false, std::memory_order_release);
      {
        std::lock_guard lk(monitor_mu_);
        monitor_cv_.notify_all();
      }
      if (monitor_thread_.joinable()) {
        monitor_thread_.join();
      }
      UnregisterHotplugObserver();
      did_stop = running_.exchange(false, std::memory_order_acq_rel);
      {
        std::lock_guard life_lock(lifecycle_mu_);
        TeardownSessionLocked();
      }
    }
    if (did_stop) {
      NotifyConn(ConnectionState::kDisconnected, "AVFoundation camera stopped");
    }
  }

  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }

  bool IsConnected() const override {
    return connected_.load(std::memory_order_acquire);
  }

  bool IsRecovering() const override {
    return reconfiguring_.load(std::memory_order_acquire);
  }

  bool IsStarting() const override {
    return starting_.load(std::memory_order_acquire);
  }

  uint64_t dropped_frames() const override {
    return dropped_.load(std::memory_order_relaxed);
  }

  void OnSampleBuffer(CMSampleBufferRef sample_buffer) {
    if (!running_.load(std::memory_order_acquire) ||
        !connected_.load(std::memory_order_acquire)) {
      return;
    }
    if (!capture_thread_init_done_.exchange(true, std::memory_order_acq_rel) &&
        config_.on_thread_start) {
      config_.on_thread_start("vision_avf_capture");
    }
    CVImageBufferRef img_buf = CMSampleBufferGetImageBuffer(sample_buffer);
    if (!img_buf) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    const int64_t delivery_ns = steady_now_ns();
    last_frame_ns_.store(delivery_ns, std::memory_order_release);
    int64_t capture_ns = delivery_ns;
    int64_t raw_pts_ns = delivery_ns;
    TimestampMappingQuality map_qual = TimestampMappingQuality::kEstimated;
    TimestampKind ts_kind = TimestampKind::kDelivery;

    // Convert hardware CMSampleBuffer PTS to host monotonic clock.
    const CMTime pts = CMSampleBufferGetPresentationTimeStamp(sample_buffer);
    AVCaptureSession* sess = session_;
    if (sess && sess.synchronizationClock && CMTIME_IS_NUMERIC(pts)) {
      const double pts_s = CMTimeGetSeconds(pts);
      if (std::isfinite(pts_s)) {
        raw_pts_ns = static_cast<int64_t>(pts_s * static_cast<double>(kNsPerS));
      }
      const CMTime host_pts = CMSyncConvertTime(
          pts, sess.synchronizationClock, CMClockGetHostTimeClock());
      const CMTime host_now = CMClockGetTime(CMClockGetHostTimeClock());
      const double age_s = CMTimeGetSeconds(CMTimeSubtract(host_now, host_pts));
      if (std::isfinite(age_s) && age_s >= 0.0 &&
          age_s <= kMaxHardwareTimestampAgeS) {
        capture_ns =
            delivery_ns -
            static_cast<int64_t>(age_s * static_cast<double>(kNsPerS));
        map_qual = TimestampMappingQuality::kExact;
        ts_kind = TimestampKind::kStartOfExposure;
      }
    }

    // Record exposure duration without altering capture_ns here so
    // CaptureMidpoint() in core/frame.hpp applies the midpoint offset once.
    uint64_t frame_exposure_ns = 0;
    PixelFormat req_fmt = PixelFormat::kGray8;
    {
      std::lock_guard lock(mutex_);
      req_fmt = requested_mode_.format;
      if (!actual_controls_.auto_exposure && actual_controls_.exposure_ms > 0.0) {
        frame_exposure_ns = static_cast<uint64_t>(std::llround(
            actual_controls_.exposure_ms * static_cast<double>(kNsPerMs)));
      }
    }

    if (CVPixelBufferLockBaseAddress(img_buf, kCVPixelBufferLock_ReadOnly) !=
        kCVReturnSuccess) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    struct PixelBufferUnlockGuard {
      CVImageBufferRef buf;
      ~PixelBufferUnlockGuard() {
        CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
      }
    } unlock_guard{img_buf};

    size_t w = 0;
    size_t h = 0;
    size_t stride = 0;
    const uint8_t* ptr = nullptr;
    size_t byte_len = 0;
    PixelFormat out_fmt = PixelFormat::kGray8;

    const OSType pix_type = CVPixelBufferGetPixelFormatType(img_buf);
    if (CVPixelBufferIsPlanar(img_buf)) {
      // Planar 420f / 420v: plane 0 is full-resolution 8-bit luma.
      w = CVPixelBufferGetWidthOfPlane(img_buf, 0);
      h = CVPixelBufferGetHeightOfPlane(img_buf, 0);
      stride = CVPixelBufferGetBytesPerRowOfPlane(img_buf, 0);
      ptr = static_cast<const uint8_t*>(
          CVPixelBufferGetBaseAddressOfPlane(img_buf, 0));
      byte_len = stride * h;
      out_fmt = PixelFormat::kGray8;
    } else {
      w = CVPixelBufferGetWidth(img_buf);
      h = CVPixelBufferGetHeight(img_buf);
      stride = CVPixelBufferGetBytesPerRow(img_buf);
      const uint8_t* base =
          static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(img_buf));
      if (base && w > 0 && h > 0) {
        if (pix_type == kCVPixelFormatType_OneComponent8) {
          ptr = base;
          byte_len = stride * h;
          out_fmt = PixelFormat::kGray8;
        } else if (pix_type == kCVPixelFormatType_422YpCbCr8_yuvs) {
          if (req_fmt != PixelFormat::kGray8) {
            // Preserve packed YUYV chroma for color/ML pipeline stages.
            ptr = base;
            byte_len = stride * h;
            out_fmt = PixelFormat::kYuyv;
          } else if (stride >= w * kYuv422BytesPerPixel) {
            // Packed YUYV (Y0 U Y1 V): extract tightly-packed Gray8 luma.
            luma_scratch_.resize(w * h);
            ExtractPackedYuv422LumaToGray8(base, static_cast<uint32_t>(w),
                                           static_cast<uint32_t>(h),
                                           static_cast<uint32_t>(stride),
                                           /*y_first=*/true,
                                           luma_scratch_.data());
            ptr = luma_scratch_.data();
            stride = w;
            byte_len = w * h;
            out_fmt = PixelFormat::kGray8;
          }
        } else if (pix_type == kCVPixelFormatType_422YpCbCr8) {
          if (stride >= w * kYuv422BytesPerPixel) {
            // Packed UYVY / 2vuy (U Y0 V Y1): extract odd bytes as Gray8 luma.
            luma_scratch_.resize(w * h);
            ExtractPackedYuv422LumaToGray8(base, static_cast<uint32_t>(w),
                                           static_cast<uint32_t>(h),
                                           static_cast<uint32_t>(stride),
                                           /*y_first=*/false,
                                           luma_scratch_.data());
            ptr = luma_scratch_.data();
            stride = w;
            byte_len = w * h;
            out_fmt = PixelFormat::kGray8;
          }
        } else if (pix_type == kCVPixelFormatType_32BGRA) {
          ptr = base;
          byte_len = stride * h;
          out_fmt = PixelFormat::kBgra8;
        }
      }
    }

    if (ptr && w > 0 && h > 0 && byte_len > 0) {
      FrameCallback cb;
      {
        std::lock_guard lock(mutex_);
        negotiated_mode_.width = static_cast<uint32_t>(w);
        negotiated_mode_.height = static_cast<uint32_t>(h);
        negotiated_mode_.format = out_fmt;
        cb = frame_cb_;
      }
      if (cb) {
        FrameMetadata meta;
        meta.camera_id = config_.camera_id;
        meta.session_id = session_id_;
        meta.sequence_number = ++seq_;
        meta.capture_time_ns = capture_ns;
        meta.raw_timestamp_ns = raw_pts_ns;
        meta.clock_domain = ClockDomain::kHostMonotonic;
        meta.timestamp_kind = ts_kind;
        meta.mapping_quality = map_qual;
        meta.exposure_ns = frame_exposure_ns;
        meta.width = static_cast<uint32_t>(w);
        meta.height = static_cast<uint32_t>(h);
        meta.stride = static_cast<uint32_t>(stride);
        meta.format = out_fmt;
        cb(Frame::Borrowed(meta, ptr, byte_len));
      }
    } else {
      dropped_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void OnDropped() { dropped_.fetch_add(1, std::memory_order_relaxed); }

  // Updates internal state under session_guard_->mu and snapshots the user
  // callback + event message so the caller invokes the callback AFTER
  // releasing session_guard_->mu (avoiding AB-BA deadlock with Stop/SetMode).
  void PrepareDeviceDisconnected(ConnectionCallback* cb_out,
                                 std::string* msg_out) {
    connected_.store(false, std::memory_order_release);
    const std::string desc(CameraFaultDescription(CameraFault::kBusDropped));
    {
      std::lock_guard lock(mutex_);
      fault_ = CameraFault::kBusDropped;
      fault_message_ = desc;
      if (cb_out) *cb_out = conn_cb_;
    }
    if (msg_out) *msg_out = desc;
    if (want_running_.load(std::memory_order_acquire)) {
      std::lock_guard lk(monitor_mu_);
      monitor_cv_.notify_all();
    }
  }

  void OnDeviceConnectedNotification() {
    if (want_running_.load(std::memory_order_acquire) &&
        !connected_.load(std::memory_order_acquire)) {
      hotplug_notified_.store(true, std::memory_order_release);
      std::lock_guard lk(monitor_mu_);
      monitor_cv_.notify_all();
    }
  }

  void PrepareSessionRuntimeError(NSError* err, ConnectionCallback* cb_out,
                                  std::string* msg_out) {
    connected_.store(false, std::memory_order_release);
    const CameraFault f = ClassifyAVFError(err);
    const char* err_utf8 =
        (err && err.localizedDescription) ? err.localizedDescription.UTF8String
                                          : nullptr;
    const std::string msg =
        err_utf8 ? std::string(err_utf8)
                 : std::string(CameraFaultDescription(f));
    {
      std::lock_guard lock(mutex_);
      fault_ = f;
      fault_message_ = msg;
      if (cb_out) *cb_out = conn_cb_;
    }
    if (msg_out) *msg_out = msg;
    if (want_running_.load(std::memory_order_acquire)) {
      std::lock_guard lk(monitor_mu_);
      monitor_cv_.notify_all();
    }
  }

 private:
  // Must be called with lifecycle_mu_ held. Populates `*conn_event_out` so the
  // caller emits NotifyConn() AFTER releasing lifecycle_mu_ (avoiding
  // re-entrancy deadlock if the user callback calls SetMode/SetControls/Stop).
  bool StartSessionOnceLocked(
      std::optional<PendingConnEvent>* conn_event_out) {
    auto record_conn = [&](ConnectionState st, std::string msg) {
      if (conn_event_out) {
        *conn_event_out = PendingConnEvent{st, std::move(msg)};
      }
    };
    @autoreleasepool {
      // 1. Check macOS TCC camera authorization explicitly.
      const AVAuthorizationStatus auth =
          [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
      if (auth == AVAuthorizationStatusDenied ||
          auth == AVAuthorizationStatusRestricted) {
        SetFault(CameraFault::kPermissionDenied,
                 std::string(CameraFaultDescription(
                     CameraFault::kPermissionDenied)));
        record_conn(ConnectionState::kError, fault_message());
        return false;
      }
      if (auth == AVAuthorizationStatusNotDetermined) {
        __block BOOL granted = NO;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                 completionHandler:^(BOOL ok) {
                                   granted = ok;
                                   dispatch_semaphore_signal(sem);
                                 }];
        dispatch_semaphore_wait(
            sem,
            dispatch_time(DISPATCH_TIME_NOW,
                          kCameraAuthPromptTimeoutS * NSEC_PER_SEC));
        if (!granted) {
          SetFault(CameraFault::kPermissionDenied,
                   "macOS Camera permission not granted. Approve Camera access "
                   "in System Settings > Privacy & Security > Camera.");
          record_conn(ConnectionState::kError, fault_message());
          return false;
        }
      }

      // 2. Locate device by pinned resolved uniqueID (once seen) or configured ID.
      const std::string search_id = ResolveSearchId();
      AVCaptureDevice* dev = FindDevice(search_id);
      if (!dev || !dev.connected) {
        SetFault(CameraFault::kBusDropped,
                 "Camera not found (unplugged or bus dropped): " + search_id);
        record_conn(ConnectionState::kDisconnected, fault_message());
        return false;
      }

      // 3. Check if another application already holds exclusive lock.
      if (dev.inUseByAnotherApplication) {
        SetFault(CameraFault::kDeviceInUse,
                 std::string(CameraFaultDescription(CameraFault::kDeviceInUse)));
        record_conn(ConnectionState::kError, fault_message());
        return false;
      }

      const std::string uid = dev.uniqueID ? dev.uniqueID.UTF8String : "";
      auto modes_snap = EnumerateDeviceModes(dev);
      {
        std::lock_guard lock(mutex_);
        device_ = dev;
        if (!uid.empty()) resolved_stable_key_ = uid;
        resolved_usb_port_ = DeriveUsbPortLabel(dev);
        if (!modes_snap.empty()) cached_supported_modes_ = std::move(modes_snap);
      }

      // Ensure UVC handle and device reference are never leaked on any partial
      // open failure below.
      bool session_committed = false;
      struct PartialOpenCleanupGuard {
        AVFoundationCameraSource* self;
        bool& committed;
        ~PartialOpenCleanupGuard() {
          if (committed) return;
          {
            std::lock_guard lock(self->mutex_);
            self->device_ = nil;
          }
          {
            std::lock_guard uvc_lock(self->uvc_mu_);
            self->uvc_.Close();
          }
        }
      } cleanup_guard{this, session_committed};

      // Probe direct IOKit UVC CT/PU controls ONCE when opening the camera
      // (strictly guarded by UVC descriptor bmControls so zero unsupported EP0
      // transfers are ever sent).
      {
        std::lock_guard uvc_lock(uvc_mu_);
        uvc_.OpenForUniqueId(uid);
        const auto caps = uvc_.QueryCapabilities();
        std::lock_guard lock(mutex_);
        capabilities_ = caps;
      }

      NSError* err = nil;
      AVCaptureDeviceInput* input =
          [AVCaptureDeviceInput deviceInputWithDevice:dev error:&err];
      if (!input || err) {
        const CameraFault classified = ClassifyAVFError(err);
        const char* err_utf8 =
            (err && err.localizedDescription) ? err.localizedDescription.UTF8String
                                              : nullptr;
        const std::string detail =
            err_utf8 ? std::string(err_utf8)
                     : std::string(CameraFaultDescription(classified));
        SetFault(classified, detail);
        record_conn(ConnectionState::kError, detail);
        return false;
      }

      session_ = [[AVCaptureSession alloc] init];
      [session_ beginConfiguration];
      if (![session_ canAddInput:input]) {
        [session_ commitConfiguration];
        session_ = nil;
        SetFault(CameraFault::kOpenFailed, "Cannot add AVFoundation input");
        record_conn(ConnectionState::kError, fault_message());
        return false;
      }
      [session_ addInput:input];

      CameraMode req_mode;
      CameraControls req_ctrls;
      {
        std::lock_guard lock(mutex_);
        req_mode = requested_mode_;
        req_ctrls = requested_controls_;
      }

      output_ = [[AVCaptureVideoDataOutput alloc] init];
      output_.alwaysDiscardsLateVideoFrames = YES;
      PixelFormat eff_fmt = PixelFormat::kGray8;
      const OSType cv_fmt =
          SelectBestPixelFormat(output_, req_mode.format, &eff_fmt);
      output_.videoSettings = @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(cv_fmt)
      };

      dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
          dispatch_queue_attr_make_with_autorelease_frequency(
              DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM),
          QOS_CLASS_USER_INTERACTIVE, 0);
      queue_ = dispatch_queue_create("vision.avfoundation.capture", qattr);
      dispatch_queue_set_specific(queue_, &kCaptureQueueSpecificKey,
                                  (__bridge void*)queue_, nullptr);
      capture_thread_init_done_.store(false, std::memory_order_release);

      delegate_ = [[VisionAVFDelegate alloc] init];
      delegate_.owner = this;
      __weak VisionAVFDelegate* weak_delegate = delegate_;
      (void)weak_delegate;
      [output_ setSampleBufferDelegate:delegate_ queue:queue_];

      if (![session_ canAddOutput:output_]) {
        [session_ commitConfiguration];
        [output_ setSampleBufferDelegate:nil queue:nil];
        delegate_.owner = nullptr;
        delegate_ = nil;
        output_ = nil;
        queue_ = nil;
        session_ = nil;
        SetFault(CameraFault::kOpenFailed, "Cannot add AVFoundation output");
        record_conn(ConnectionState::kError, fault_message());
        return false;
      }
      [session_ addOutput:output_];

      // Configure activeFormat and frame duration AFTER adding both input and
      // output so addOutput does not reset them via sessionPreset.
      CameraMode eff_req_mode = req_mode;
      eff_req_mode.format = eff_fmt;
      ConfigureDeviceMode(dev, eff_req_mode);
      [session_ commitConfiguration];

      RegisterSessionObservers(dev, session_);

      const int64_t now_ns = steady_now_ns();
      session_id_ = static_cast<uint64_t>(now_ns);
      session_start_ns_.store(now_ns, std::memory_order_release);
      last_frame_ns_.store(0, std::memory_order_release);
      seq_ = 0;

      // Mark connected before startRunning so the earliest callbacks are kept.
      connected_.store(true, std::memory_order_release);
      [session_ startRunning];

      // Verify startRunning actually succeeded and no synchronous runtime error
      // or USB disconnect cleared connected_ during startRunning.
      if (!session_.running || !connected_.load(std::memory_order_acquire)) {
        const bool had_fault = (fault() != CameraFault::kNone);
        TeardownSessionLocked();
        if (!had_fault) {
          SetFault(CameraFault::kBusDropped,
                   "AVFoundation capture session failed to start running");
        }
        record_conn(ConnectionState::kError, fault_message());
        return false;
      }

      // On macOS, commitConfiguration / startRunning under default
      // sessionPreset=High (and UVCAssistant STREAMON) can snap activeFormat
      // or activeVideoMinFrameDuration back to the format default (e.g.
      // 1920x1080 or 120 FPS). Verify after startRunning and re-lock if needed,
      // then read back the true hardware-negotiated mode.
      const CameraMode post_start =
          ReadNegotiatedModeFromDevice(dev, eff_req_mode);
      if (post_start.width != req_mode.width ||
          post_start.height != req_mode.height ||
          std::abs(post_start.fps - req_mode.fps) > kModeFpsMismatchTolerance) {
        ConfigureDeviceMode(dev, eff_req_mode);
      }
      const CameraMode final_neg =
          ReadNegotiatedModeFromDevice(dev, eff_req_mode);
      {
        std::lock_guard lock(mutex_);
        negotiated_mode_ = final_neg;
      }

      // Apply UVC/AVF controls AFTER final mode lock & stream start (some UVC
      // cameras reset exposure registers on STREAMON / VS_COMMIT).
      ApplyControls(dev, req_ctrls);

      session_committed = true;
      SetFault(CameraFault::kNone, "");
      record_conn(ConnectionState::kConnected,
                  "AVFoundation camera streaming");
      return true;
    }
  }

  void TeardownSessionLocked() {
    connected_.store(false, std::memory_order_release);
    @autoreleasepool {
      UnregisterSessionObservers();
      AVCaptureSession* sess = session_;
      AVCaptureVideoDataOutput* out = output_;
      VisionAVFDelegate* del = delegate_;
      dispatch_queue_t q = queue_;

      if (sess) {
        [sess stopRunning];
      }
      if (out) {
        [out setSampleBufferDelegate:nil queue:nil];
      }
      // Drain any in-flight OnSampleBuffer callback on the serial queue before
      // clearing delegate_.owner (prevents UAF on stop/reconnect/destruction).
      if (q) {
        const bool on_self_queue =
            dispatch_get_specific(&kCaptureQueueSpecificKey) ==
            (__bridge void*)q;
        if (!on_self_queue) {
          dispatch_sync(q, ^{});
        }
      }
      if (del) {
        del.owner = nullptr;
      }

      session_ = nil;
      output_ = nil;
      delegate_ = nil;
      queue_ = nil;
      {
        std::lock_guard lock(mutex_);
        device_ = nil;
      }
      {
        std::lock_guard uvc_lock(uvc_mu_);
        uvc_.Close();
      }
    }
  }

  void StartMonitorThread() {
    std::lock_guard lk(monitor_mu_);
    if (monitor_thread_.joinable()) return;
    monitor_thread_ = std::thread([this]() {
      int backoff_ms = kReconnectInitialBackoffMs;
      while (want_running_.load(std::memory_order_acquire)) {
        if (connected_.load(std::memory_order_acquire)) {
          // Watchdog tick every kWatchdogTickIntervalMs (interruptible
          // immediately by Stop() or disconnect notifications).
          {
            std::unique_lock ul(monitor_mu_);
            monitor_cv_.wait_for(
                ul, std::chrono::milliseconds(kWatchdogTickIntervalMs),
                [this]() {
                  return !want_running_.load(std::memory_order_acquire) ||
                         !connected_.load(std::memory_order_acquire);
                });
          }
          if (!want_running_.load(std::memory_order_acquire)) break;
          if (connected_.load(std::memory_order_acquire)) {
            std::optional<PendingConnEvent> stall_event;
            if (CheckStreamStalled(&stall_event)) {
              if (stall_event.has_value()) {
                NotifyConn(stall_event->state, stall_event->message);
              }
              backoff_ms = kReconnectInitialBackoffMs;
              // Fall straight through to reconnect below.
            } else {
              backoff_ms = kReconnectInitialBackoffMs;
              continue;
            }
          }
        }

        if (!want_running_.load(std::memory_order_acquire)) break;
        if (reconfiguring_.load(std::memory_order_acquire)) {
          std::unique_lock ul(monitor_mu_);
          monitor_cv_.wait_for(
              ul, std::chrono::milliseconds(kReconfigureWaitPollMs), [this]() {
                return !want_running_.load(std::memory_order_acquire) ||
                       !reconfiguring_.load(std::memory_order_acquire);
              });
          continue;
        }

        // Disconnected or stalled: tear down stale AVCaptureSession, wait
        // bounded backoff (interruptible immediately by USB hotplug connect),
        // and reopen cleanly while marking reconfiguring_ so outer hotplug
        // loops do not fight in-flight recovery.
        bool skip_reconnect = false;
        std::optional<PendingConnEvent> stall_event;
        {
          std::lock_guard life_lock(lifecycle_mu_);
          if (!want_running_.load(std::memory_order_acquire) ||
              reconfiguring_.load(std::memory_order_acquire) ||
              (connected_.load(std::memory_order_acquire) &&
               !CheckStreamStalled(&stall_event))) {
            skip_reconnect = true;
          } else {
            reconfiguring_.store(true, std::memory_order_release);
            TeardownSessionLocked();
          }
        }
        if (stall_event.has_value()) {
          NotifyConn(stall_event->state, stall_event->message);
        }
        if (skip_reconnect) continue;

        struct ReconfigResetGuard {
          std::atomic<bool>& flag;
          ~ReconfigResetGuard() { flag.store(false, std::memory_order_release); }
        } reconfig_guard{reconfiguring_};

        {
          std::unique_lock ul(monitor_mu_);
          monitor_cv_.wait_for(
              ul, std::chrono::milliseconds(backoff_ms), [this]() {
                return !want_running_.load(std::memory_order_acquire) ||
                       hotplug_notified_.load(std::memory_order_acquire);
              });
          hotplug_notified_.store(false, std::memory_order_release);
        }
        if (!want_running_.load(std::memory_order_acquire)) break;

        bool reopened = false;
        bool aborted_stop = false;
        std::optional<PendingConnEvent> reopen_event;
        {
          std::lock_guard life_lock(lifecycle_mu_);
          if (!want_running_.load(std::memory_order_acquire)) {
            aborted_stop = true;
          } else {
            reopened = StartSessionOnceLocked(&reopen_event);
          }
        }
        if (aborted_stop) break;
        if (reopen_event.has_value()) {
          NotifyConn(reopen_event->state, reopen_event->message);
        }
        if (reopened) {
          backoff_ms = kReconnectInitialBackoffMs;
        } else if (fault() == CameraFault::kPermissionDenied) {
          // Permanent macOS TCC denial: stop retrying until user grants access.
          want_running_.store(false, std::memory_order_release);
          running_.store(false, std::memory_order_release);
          break;
        } else {
          backoff_ms = std::min(backoff_ms * 2, kReconnectMaxBackoffMs);
        }
      }
    });
  }

  // Detects silent USB freezes or quick USB bounces where AVFoundation does not
  // fire AVCaptureDeviceWasDisconnectedNotification.
  bool CheckStreamStalled(std::optional<PendingConnEvent>* conn_event_out) {
    @autoreleasepool {
    const int64_t now_ns = steady_now_ns();
    const int64_t last_f = last_frame_ns_.load(std::memory_order_acquire);
    const int64_t start_t = session_start_ns_.load(std::memory_order_acquire);
    const int64_t ref_ns = (last_f > 0) ? last_f : start_t;
    if (ref_ns <= 0 || now_ns <= ref_ns) return false;

    double exp_ms = 0.0;
    double fps = kFallbackWatchdogFps;
    bool dev_disconnected = false;
    {
      std::lock_guard lock(mutex_);
      exp_ms = std::max(actual_controls_.exposure_ms,
                        requested_controls_.exposure_ms);
      if (negotiated_mode_.fps > 0.0) fps = negotiated_mode_.fps;
      if (device_ && !device_.connected) {
        dev_disconnected = true;
      }
    }

    const double exp_bound_ms =
        (std::isfinite(exp_ms) && exp_ms > 0.0)
            ? (kStallExposureMultiplier * exp_ms)
            : 0.0;
    const double fps_bound_ms =
        (std::isfinite(fps) && fps > 0.0)
            ? ((kStallFrameBudgetCount * kMsPerS) / fps)
            : 0.0;
    const double base_ms =
        (last_f == 0) ? kStallInitialFrameLimitMs : kStallActiveStreamLimitMs;
    const double limit_ms = std::max({base_ms, exp_bound_ms, fps_bound_ms});
    const double elapsed_ms = static_cast<double>(now_ns - ref_ns) * kMsPerNs;

    if (!dev_disconnected && elapsed_ms < limit_ms) {
      return false;
    }

    connected_.store(false, std::memory_order_release);
    std::string reason =
        dev_disconnected
            ? "Camera disconnected from USB bus; attempting reconnect."
            : ("Camera stream stalled (no frames for " +
               std::to_string(static_cast<int>(elapsed_ms)) +
               " ms); attempting reconnect.");
    SetFault(CameraFault::kBusDropped, reason);
    if (conn_event_out) {
      *conn_event_out =
          PendingConnEvent{ConnectionState::kDisconnected, std::move(reason)};
    }
    return true;
    }
  }

  static CameraMode ReadNegotiatedModeFromDevice(AVCaptureDevice* dev,
                                                 const CameraMode& fallback) {
    CameraMode neg = fallback;
    if (!dev) return neg;
    if (dev.activeFormat) {
      CMVideoDimensions dims = CMVideoFormatDescriptionGetDimensions(
          dev.activeFormat.formatDescription);
      if (dims.width > 0 && dims.height > 0) {
        neg.width = static_cast<uint32_t>(dims.width);
        neg.height = static_cast<uint32_t>(dims.height);
      }
    }
    const CMTime min_dur = dev.activeVideoMinFrameDuration;
    if (CMTIME_IS_NUMERIC(min_dur) && min_dur.value > 0 &&
        min_dur.timescale > 0) {
      const double actual_fps = static_cast<double>(min_dur.timescale) /
                                static_cast<double>(min_dur.value);
      if (std::isfinite(actual_fps) && actual_fps > 0.0) {
        neg.fps = actual_fps;
      }
    } else if (dev.activeFormat &&
               dev.activeFormat.videoSupportedFrameRateRanges.count > 0) {
      neg.fps =
          dev.activeFormat.videoSupportedFrameRateRanges.firstObject.maxFrameRate;
    }
    return neg;
  }

  void ConfigureDeviceMode(AVCaptureDevice* dev, const CameraMode& req) {
    if (!dev) return;
    AVCaptureDeviceFormat* best_fmt = nil;
    AVFrameRateRange* best_range = nil;
    double best_score = std::numeric_limits<double>::infinity();

    const bool high_bandwidth_req =
        (static_cast<double>(req.width) * static_cast<double>(req.height) *
             std::max(1.0, req.fps) >=
         kHighBandwidthPixelRate);

    for (AVCaptureDeviceFormat* fmt in dev.formats) {
      CMVideoDimensions dims =
          CMVideoFormatDescriptionGetDimensions(fmt.formatDescription);
      if (dims.width <= 0 || dims.height <= 0) continue;
      const double dim_err =
          std::abs(static_cast<double>(dims.width) - req.width) +
          std::abs(static_cast<double>(dims.height) - req.height);
      const FourCharCode subtype =
          CMFormatDescriptionGetMediaSubType(fmt.formatDescription);
      // Tie-break equal (dim, fps) matches: at high res/fps, prefer MJPG or
      // 1-byte/px monochrome over 2-byte/px YUYV/UYVY so dual USB 2.0 cameras
      // on a shared 480 Mbps hub don't saturate USB bandwidth.
      double fmt_penalty = 0.0;
      if (high_bandwidth_req) {
        const bool is_mjpg = (subtype == kCMVideoCodecType_JPEG_OpenDML ||
                              subtype == kCMVideoCodecType_JPEG);
        const bool is_mono = (req.format == PixelFormat::kGray8) &&
                             (subtype == kCVPixelFormatType_OneComponent8);
        if (!is_mjpg && !is_mono) {
          fmt_penalty = kUncompressedYuvFormatPenalty;
        }
      }
      for (AVFrameRateRange* r in fmt.videoSupportedFrameRateRanges) {
        double fps_err = 0.0;
        if (req.fps < r.minFrameRate - kFpsBoundaryEps) {
          fps_err = r.minFrameRate - req.fps;
        } else if (req.fps > r.maxFrameRate + kFpsBoundaryEps) {
          fps_err = req.fps - r.maxFrameRate;
        }
        const double range_span_tie =
            std::max(0.0, r.maxFrameRate - r.minFrameRate) *
            kModeScoreRangeSpanTieWeight;
        const double score = dim_err * kModeScoreDimWeight +
                             fps_err * kModeScoreFpsWeight + fmt_penalty +
                             range_span_tie;
        if (score < best_score) {
          best_score = score;
          best_fmt = fmt;
          best_range = r;
        }
      }
    }

    NSError* cfg_err = nil;
    if (best_fmt && [dev lockForConfiguration:&cfg_err]) {
      @try {
        dev.activeFormat = best_fmt;
        if (best_range) {
          const CMTime dur = SafeFrameDurationForRange(req.fps, best_range);
          ApplyDeviceFrameDurationLocked(dev, dur);
        }
      } @catch (NSException*) {
        // Never allow an Objective-C driver exception to abort the daemon.
      } @finally {
        [dev unlockForConfiguration];
      }
    }

    const CameraMode neg = ReadNegotiatedModeFromDevice(dev, req);
    std::lock_guard lock(mutex_);
    negotiated_mode_ = neg;
  }

  bool ApplyControls(AVCaptureDevice* dev, const CameraControls& controls) {
    bool uvc_used = false;
    bool exp_ok = true;
    bool gain_ok = true;
    bool readback_ok = true;
    CameraControls readback = controls;

    bool manual_gain_supported = false;
    bool manual_exposure_supported = false;
    {
      std::lock_guard lock(mutex_);
      manual_gain_supported = capabilities_.manual_gain_supported;
      manual_exposure_supported = capabilities_.manual_exposure_supported;
    }

    {
      std::lock_guard uvc_lock(uvc_mu_);
      if (uvc_.is_open()) {
        uvc_used = true;
        if (controls.auto_exposure) {
          exp_ok =
              manual_exposure_supported ? uvc_.SetAutoExposure(true) : true;
        } else {
          exp_ok = uvc_.SetExposureMs(controls.exposure_ms);
        }
        if (manual_gain_supported) {
          gain_ok = uvc_.SetGain(controls.gain, controls.auto_gain);
          readback_ok = uvc_.ReadActualControls(&readback);
          if (controls.auto_gain && !gain_ok) {
            readback.auto_gain = false;
          }
        } else {
          // Exposure-only UVC camera: auto_gain=true is the native state;
          // manual gain requests fail closed.
          gain_ok = controls.auto_gain;
          readback_ok = uvc_.ReadActualControls(&readback);
          readback.auto_gain = true;
          readback.gain = 0.0;
        }
      }
    }

    if (!uvc_used && dev) {
      NSError* cfg_err = nil;
      if ([dev lockForConfiguration:&cfg_err]) {
        @try {
          if (controls.auto_exposure &&
              [dev isExposureModeSupported:
                       AVCaptureExposureModeContinuousAutoExposure]) {
            dev.exposureMode = AVCaptureExposureModeContinuousAutoExposure;
          }
        } @catch (NSException*) {
        } @finally {
          [dev unlockForConfiguration];
        }
      }
    }

    std::lock_guard lock(mutex_);
    if (uvc_used) {
      uvc_exposure_apply_failed_ =
          (!exp_ok || (!readback_ok && capabilities_.manual_exposure_supported));
      uvc_gain_apply_failed_ =
          (!gain_ok || (!readback_ok && capabilities_.manual_gain_supported));
      if (readback_ok) {
        actual_controls_ = readback;
      }
      if (!capabilities_.manual_gain_supported) {
        actual_controls_.auto_gain = true;
        actual_controls_.gain = 0.0;
      }
      if (!capabilities_.manual_exposure_supported) {
        actual_controls_.auto_exposure = true;
      }
      return exp_ok && gain_ok && readback_ok;
    } else {
      uvc_exposure_apply_failed_ = false;
      uvc_gain_apply_failed_ = false;
      actual_controls_ = requested_controls_;
      if (!capabilities_.manual_exposure_supported) {
        actual_controls_.auto_exposure = true;
        if (!requested_controls_.auto_exposure) {
          actual_controls_.exposure_ms =
              negotiated_mode_.fps > 0.0 ? (kMsPerS / negotiated_mode_.fps)
                                         : kDefaultFallbackExposureMs;
        }
      }
      if (!capabilities_.manual_gain_supported) {
        actual_controls_.auto_gain = true;
        if (!requested_controls_.auto_gain) {
          actual_controls_.gain = 0.0;
        }
      }
      if (dev) {
        const AVCaptureExposureMode em = dev.exposureMode;
        actual_controls_.auto_exposure =
            (em == AVCaptureExposureModeAutoExpose ||
             em == AVCaptureExposureModeContinuousAutoExposure);
      }
      return (controls.auto_exposure || capabilities_.manual_exposure_supported) &&
             (controls.auto_gain || capabilities_.manual_gain_supported);
    }
  }

  struct NotificationGuard {
    std::mutex mu;
    AVFoundationCameraSource* owner{nullptr};
  };

  void RegisterHotplugObserver() {
    if (connect_obs_) return;
    auto guard = std::make_shared<NotificationGuard>();
    guard->owner = this;
    hotplug_guard_ = guard;
    NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
    __weak id weak_nc = nc;
    (void)weak_nc;
    connect_obs_ = [nc addObserverForName:AVCaptureDeviceWasConnectedNotification
                                   object:nil
                                    queue:nil
                               usingBlock:^(NSNotification*) {
                                 std::lock_guard lk(guard->mu);
                                 if (guard->owner) {
                                   guard->owner->OnDeviceConnectedNotification();
                                 }
                               }];
  }

  void UnregisterHotplugObserver() {
    if (connect_obs_) {
      [[NSNotificationCenter defaultCenter] removeObserver:connect_obs_];
      connect_obs_ = nil;
    }
    if (hotplug_guard_) {
      std::lock_guard lk(hotplug_guard_->mu);
      hotplug_guard_->owner = nullptr;
      hotplug_guard_.reset();
    }
  }

  void RegisterSessionObservers(AVCaptureDevice* dev, AVCaptureSession* sess) {
    UnregisterSessionObservers();
    auto guard = std::make_shared<NotificationGuard>();
    guard->owner = this;
    session_guard_ = guard;
    NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
    disconnect_obs_ = [nc addObserverForName:AVCaptureDeviceWasDisconnectedNotification
                                      object:dev
                                       queue:nil
                                  usingBlock:^(NSNotification*) {
                                    ConnectionCallback cb;
                                    std::string msg;
                                    {
                                      std::lock_guard lk(guard->mu);
                                      if (guard->owner) {
                                        guard->owner->PrepareDeviceDisconnected(
                                            &cb, &msg);
                                      }
                                    }
                                    if (cb) {
                                      cb(ConnectionState::kDisconnected, msg);
                                    }
                                  }];
    runtime_err_obs_ = [nc addObserverForName:AVCaptureSessionRuntimeErrorNotification
                                       object:sess
                                        queue:nil
                                   usingBlock:^(NSNotification* note) {
                                     NSError* e = note.userInfo[AVCaptureSessionErrorKey];
                                     ConnectionCallback cb;
                                     std::string msg;
                                     {
                                       std::lock_guard lk(guard->mu);
                                       if (guard->owner) {
                                         guard->owner->PrepareSessionRuntimeError(
                                             e, &cb, &msg);
                                       }
                                     }
                                     if (cb) {
                                       cb(ConnectionState::kError, msg);
                                     }
                                   }];
  }

  void UnregisterSessionObservers() {
    NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
    if (disconnect_obs_) {
      [nc removeObserver:disconnect_obs_];
      disconnect_obs_ = nil;
    }
    if (runtime_err_obs_) {
      [nc removeObserver:runtime_err_obs_];
      runtime_err_obs_ = nil;
    }
    if (session_guard_) {
      std::lock_guard lk(session_guard_->mu);
      session_guard_->owner = nullptr;
      session_guard_.reset();
    }
  }

  void SetFault(CameraFault f, std::string msg) {
    std::lock_guard lock(mutex_);
    fault_ = f;
    fault_message_ = std::move(msg);
  }

  std::string ResolveSearchId() const {
    std::lock_guard lock(mutex_);
    if (!resolved_stable_key_.empty()) return resolved_stable_key_;
    return config_.device_path;
  }

  static AVCaptureDevice* FindDevice(const std::string& id) {
    if (!id.empty()) {
      NSString* uid = [NSString stringWithUTF8String:id.c_str()];
      if (AVCaptureDevice* exact = [AVCaptureDevice deviceWithUniqueID:uid]) {
        return exact;
      }
    }
    AVCaptureDeviceDiscoverySession* disc = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:VideoDeviceTypes()
                              mediaType:AVMediaTypeVideo
                               position:AVCaptureDevicePositionUnspecified];
    if (id.empty()) return disc.devices.firstObject;
    for (AVCaptureDevice* d in disc.devices) {
      if ((d.uniqueID && id == d.uniqueID.UTF8String) ||
          (d.localizedName && id == d.localizedName.UTF8String)) {
        return d;
      }
    }
    return nil;
  }

  void NotifyConn(ConnectionState st, const std::string& msg) {
    ConnectionCallback cb;
    {
      std::lock_guard lock(mutex_);
      cb = conn_cb_;
    }
    if (cb) cb(st, msg);
  }

  CameraSourceConfig config_;
  std::mutex start_stop_mu_;
  mutable std::mutex mutex_;
  std::mutex lifecycle_mu_;
  CameraMode requested_mode_;
  CameraMode negotiated_mode_;
  std::vector<CameraMode> cached_supported_modes_;
  CameraControls requested_controls_;
  CameraControls actual_controls_;
  bool uvc_exposure_apply_failed_{false};
  bool uvc_gain_apply_failed_{false};
  ControlCapabilities capabilities_;
  CameraFault fault_{CameraFault::kNone};
  std::string fault_message_;
  std::string resolved_stable_key_;
  std::string resolved_usb_port_;
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;

  mutable std::mutex uvc_mu_;
  MacUvcController uvc_;

  AVCaptureDevice* device_{nil};
  AVCaptureSession* session_{nil};
  AVCaptureVideoDataOutput* output_{nil};
  VisionAVFDelegate* delegate_{nil};
  dispatch_queue_t queue_{nil};
  id disconnect_obs_{nil};
  id runtime_err_obs_{nil};
  id connect_obs_{nil};
  std::shared_ptr<NotificationGuard> hotplug_guard_;
  std::shared_ptr<NotificationGuard> session_guard_;

  std::vector<uint8_t> luma_scratch_;
  std::atomic<bool> want_running_{false};
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> reconfiguring_{false};
  std::atomic<bool> starting_{false};
  std::atomic<bool> hotplug_notified_{false};
  std::atomic<bool> capture_thread_init_done_{false};
  std::atomic<uint64_t> dropped_{0};
  std::atomic<int64_t> session_start_ns_{0};
  std::atomic<int64_t> last_frame_ns_{0};
  uint64_t session_id_{1};
  uint64_t seq_{0};

  std::mutex monitor_mu_;
  std::condition_variable monitor_cv_;
  std::thread monitor_thread_;
};

}  // namespace

std::vector<CaptureDevice> EnumerateCaptureDevices() {
  std::vector<CaptureDevice> devices;
  @autoreleasepool {
    // Pure AVFoundation discovery — NEVER open IOUSBDeviceInterface or send
    // USB EP0 control transfers during periodic enumeration, because sending
    // control requests on already-streaming UVC cameras can stall EP0 and
    // destabilize active isochronous capture! UVC controls are probed once in
    // AVFoundationCameraSource::StartSessionOnceLocked() when opening a camera.
    AVCaptureDeviceDiscoverySession* disc = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:VideoDeviceTypes()
                              mediaType:AVMediaTypeVideo
                               position:AVCaptureDevicePositionUnspecified];
    for (AVCaptureDevice* d in disc.devices) {
      CaptureDevice cd;
      cd.id = d.uniqueID ? d.uniqueID.UTF8String : "";
      cd.name = d.localizedName ? d.localizedName.UTF8String : cd.id;
      cd.stable_key = cd.id;
      cd.usb_port = DeriveUsbPortLabel(d);
      cd.hardware_id = ExtractMacOsUsbVidPidFromUniqueId(cd.id);
      cd.capabilities.manual_exposure_supported = false;
      cd.capabilities.manual_gain_supported = false;
      cd.capabilities.notes =
          "UVC controls are probed when the camera stream opens.";
      cd.modes = EnumerateDeviceModes(d);
      devices.push_back(std::move(cd));
    }
  }
  return devices;
}

std::unique_ptr<CameraSource> CreatePlatformCameraSource(
    const CameraSourceConfig& config) {
  return std::make_unique<AVFoundationCameraSource>(config);
}

}  // namespace vision

@implementation VisionAVFDelegate
- (void)captureOutput:(AVCaptureOutput*)output
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
           fromConnection:(AVCaptureConnection*)connection {
  (void)output;
  (void)connection;
  @autoreleasepool {
    if (self.owner) {
      static_cast<vision::AVFoundationCameraSource*>(self.owner)
          ->OnSampleBuffer(sampleBuffer);
    }
  }
}

- (void)captureOutput:(AVCaptureOutput*)output
    didDropSampleBuffer:(CMSampleBufferRef)sampleBuffer
         fromConnection:(AVCaptureConnection*)connection {
  (void)output;
  (void)sampleBuffer;
  (void)connection;
  @autoreleasepool {
    if (self.owner) {
      static_cast<vision::AVFoundationCameraSource*>(self.owner)->OnDropped();
    }
  }
}
@end
