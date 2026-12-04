#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <atomic>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

#include "core/capture/camera_factory.hpp"

@interface VisionAVFDelegate
    : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, assign) void* owner;
@end

namespace vision {
namespace {

class AVFoundationCameraSource final : public CameraSource {
 public:
  explicit AVFoundationCameraSource(CameraSourceConfig config)
      : config_(std::move(config)),
        mode_{config_.width, config_.height, config_.fps, PixelFormat::kGray8},
        controls_(config_.controls) {}

  ~AVFoundationCameraSource() override { Stop(); }

  uint32_t camera_id() const override { return config_.camera_id; }
  std::string device_id() const override { return config_.device_path; }
  std::string name() const override { return config_.name; }

  std::vector<CameraMode> SupportedModes() const override {
    std::vector<CameraMode> modes;
    @autoreleasepool {
      AVCaptureDevice* dev = FindDevice(config_.device_path);
      if (!dev) return modes;
      for (AVCaptureDeviceFormat* fmt in dev.formats) {
        CMVideoDimensions dims =
            CMVideoFormatDescriptionGetDimensions(fmt.formatDescription);
        for (AVFrameRateRange* range in fmt.videoSupportedFrameRateRanges) {
          modes.push_back(CameraMode{
              static_cast<uint32_t>(dims.width),
              static_cast<uint32_t>(dims.height),
              range.maxFrameRate,
              PixelFormat::kGray8,
          });
        }
      }
    }
    return modes;
  }

  CameraMode CurrentMode() const override {
    std::lock_guard lock(mutex_);
    return mode_;
  }

  bool SetMode(const CameraMode& mode) override {
    std::lock_guard lock(mutex_);
    mode_ = mode;
    return true;
  }

  CameraControls GetControls() const override {
    std::lock_guard lock(mutex_);
    return controls_;
  }

  bool SetControls(const CameraControls& controls) override {
    std::lock_guard lock(mutex_);
    controls_ = controls;
    return true;
  }

  void SetFrameCallback(FrameCallback callback) override {
    std::lock_guard lock(mutex_);
    frame_cb_ = std::move(callback);
  }

  void SetConnectionCallback(ConnectionCallback callback) override {
    std::lock_guard lock(mutex_);
    conn_cb_ = std::move(callback);
  }

  bool Start() override {
    if (running_.exchange(true)) return true;
    @autoreleasepool {
      AVCaptureDevice* dev = FindDevice(config_.device_path);
      if (!dev) {
        running_.store(false);
        NotifyConn(ConnectionState::kError,
                   "AVFoundation device not found: " + config_.device_path);
        return false;
      }

      NSError* err = nil;
      AVCaptureDeviceInput* input =
          [AVCaptureDeviceInput deviceInputWithDevice:dev error:&err];
      if (!input || err) {
        running_.store(false);
        NotifyConn(ConnectionState::kError,
                   err ? std::string(err.localizedDescription.UTF8String)
                       : "failed to open AVFoundation input");
        return false;
      }

      session_ = [[AVCaptureSession alloc] init];
      [session_ beginConfiguration];
      if (![session_ canAddInput:input]) {
        [session_ commitConfiguration];
        session_ = nil;
        running_.store(false);
        NotifyConn(ConnectionState::kError, "cannot add AVFoundation input");
        return false;
      }
      [session_ addInput:input];

      AVCaptureVideoDataOutput* output =
          [[AVCaptureVideoDataOutput alloc] init];
      output.alwaysDiscardsLateVideoFrames = YES;
      output.videoSettings = @{
        (id)kCVPixelBufferPixelFormatTypeKey :
            @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
      };

      queue_ = dispatch_queue_create("vision.avfoundation.capture",
                                     DISPATCH_QUEUE_SERIAL);
      delegate_ = [[VisionAVFDelegate alloc] init];
      delegate_.owner = this;
      [output setSampleBufferDelegate:delegate_ queue:queue_];

      if (![session_ canAddOutput:output]) {
        [session_ commitConfiguration];
        session_ = nil;
        running_.store(false);
        NotifyConn(ConnectionState::kError, "cannot add AVFoundation output");
        return false;
      }
      [session_ addOutput:output];
      [session_ commitConfiguration];
      [session_ startRunning];

      connected_.store(true);
      NotifyConn(ConnectionState::kConnected, "AVFoundation camera streaming");
      return true;
    }
  }

  void Stop() override {
    if (!running_.exchange(false)) return;
    @autoreleasepool {
      if (session_) {
        [session_ stopRunning];
        session_ = nil;
      }
      delegate_ = nil;
      queue_ = nil;
    }
    connected_.store(false);
    NotifyConn(ConnectionState::kDisconnected, "AVFoundation camera stopped");
  }

  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }

  bool IsConnected() const override {
    return connected_.load(std::memory_order_acquire);
  }

  uint64_t dropped_frames() const override {
    return dropped_.load(std::memory_order_relaxed);
  }

  void OnSampleBuffer(CMSampleBufferRef sample_buffer) {
    if (!running_.load(std::memory_order_acquire)) return;
    CVImageBufferRef img_buf = CMSampleBufferGetImageBuffer(sample_buffer);
    if (!img_buf) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    const int64_t capture_ns = steady_now_ns();
    CVPixelBufferLockBaseAddress(img_buf, kCVPixelBufferLock_ReadOnly);
    const size_t w = CVPixelBufferGetWidthOfPlane(img_buf, 0);
    const size_t h = CVPixelBufferGetHeightOfPlane(img_buf, 0);
    const size_t stride = CVPixelBufferGetBytesPerRowOfPlane(img_buf, 0);
    const uint8_t* luma = static_cast<const uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(img_buf, 0));

    if (luma && w > 0 && h > 0) {
      FrameCallback cb;
      {
        std::lock_guard lock(mutex_);
        cb = frame_cb_;
      }
      if (cb) {
        FrameMetadata meta;
        meta.camera_id = config_.camera_id;
        meta.session_id = 1;
        meta.sequence_number = ++seq_;
        meta.capture_time_ns = capture_ns;
        meta.raw_timestamp_ns = capture_ns;
        meta.clock_domain = ClockDomain::kHostMonotonic;
        meta.timestamp_kind = TimestampKind::kPresentation;
        meta.mapping_quality = TimestampMappingQuality::kEstimated;
        meta.width = static_cast<uint32_t>(w);
        meta.height = static_cast<uint32_t>(h);
        meta.stride = static_cast<uint32_t>(stride);
        meta.format = PixelFormat::kGray8;
        cb(Frame::Borrowed(meta, luma, stride * h));
      }
    }
    CVPixelBufferUnlockBaseAddress(img_buf, kCVPixelBufferLock_ReadOnly);
  }

  void OnDropped() { dropped_.fetch_add(1, std::memory_order_relaxed); }

 private:
  static AVCaptureDevice* FindDevice(const std::string& id) {
    if (!id.empty()) {
      NSString* uid = [NSString stringWithUTF8String:id.c_str()];
      if (AVCaptureDevice* exact = [AVCaptureDevice deviceWithUniqueID:uid]) {
        return exact;
      }
    }
    NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray arrayWithObjects:
        AVCaptureDeviceTypeBuiltInWideAngleCamera, nil];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
      [types addObject:AVCaptureDeviceTypeExternal];
    }
#endif
    AVCaptureDeviceDiscoverySession* disc = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:types
                              mediaType:AVMediaTypeVideo
                               position:AVCaptureDevicePositionUnspecified];
    if (id.empty()) return disc.devices.firstObject;
    for (AVCaptureDevice* d in disc.devices) {
      if (id == d.uniqueID.UTF8String || id == d.localizedName.UTF8String) {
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
  mutable std::mutex mutex_;
  CameraMode mode_;
  CameraControls controls_;
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;
  AVCaptureSession* session_{nil};
  VisionAVFDelegate* delegate_{nil};
  dispatch_queue_t queue_{nil};
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<uint64_t> dropped_{0};
  uint64_t seq_{0};
};

}  // namespace

std::vector<CaptureDevice> EnumerateCaptureDevices() {
  std::vector<CaptureDevice> devices;
  @autoreleasepool {
    NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray arrayWithObjects:
        AVCaptureDeviceTypeBuiltInWideAngleCamera, nil];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
      [types addObject:AVCaptureDeviceTypeExternal];
    }
#endif
    AVCaptureDeviceDiscoverySession* disc = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:types
                              mediaType:AVMediaTypeVideo
                               position:AVCaptureDevicePositionUnspecified];
    for (AVCaptureDevice* d in disc.devices) {
      CaptureDevice cd;
      cd.id = d.uniqueID ? d.uniqueID.UTF8String : "";
      cd.name = d.localizedName ? d.localizedName.UTF8String : cd.id;
      for (AVCaptureDeviceFormat* fmt in d.formats) {
        CMVideoDimensions dims =
            CMVideoFormatDescriptionGetDimensions(fmt.formatDescription);
        for (AVFrameRateRange* range in fmt.videoSupportedFrameRateRanges) {
          cd.modes.push_back(CameraMode{
              static_cast<uint32_t>(dims.width),
              static_cast<uint32_t>(dims.height),
              range.maxFrameRate,
              PixelFormat::kGray8,
          });
        }
      }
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
  if (self.owner) {
    static_cast<vision::AVFoundationCameraSource*>(self.owner)
        ->OnSampleBuffer(sampleBuffer);
  }
}

- (void)captureOutput:(AVCaptureOutput*)output
    didDropSampleBuffer:(CMSampleBufferRef)sampleBuffer
         fromConnection:(AVCaptureConnection*)connection {
  (void)output;
  (void)sampleBuffer;
  (void)connection;
  if (self.owner) {
    static_cast<vision::AVFoundationCameraSource*>(self.owner)->OnDropped();
  }
}
@end
