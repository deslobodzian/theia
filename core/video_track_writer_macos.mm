#include "core/video_track_writer.hpp"

#import <AVFoundation/AVFoundation.h>
#import <Accelerate/Accelerate.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace vision {
namespace {

// Co-owned by MacOsVideoTrackWriter and TheiaFmp4SegmentDelegate so an
// AVFoundation callback arriving after a Finalize() timeout never touches a
// destroyed mutex or FILE*.
struct SegmentFileSink {
  std::mutex mu;
  FILE* file{nullptr};
  std::atomic<uint64_t> bytes_written{0};
  std::atomic<bool> write_failed{false};
  std::atomic<uint64_t> segments_written{0};

  explicit SegmentFileSink(FILE* f) : file(f) {}
  ~SegmentFileSink() { (void)Close(); }

  bool Close() noexcept {
    std::lock_guard lock(mu);
    if (!file) return true;
    const bool flush_ok = (std::fflush(file) == 0);
    const int fd = ::fileno(file);
    const bool sync_ok =
        flush_ok && ((::fcntl(fd, F_FULLFSYNC) == 0) || (::fsync(fd) == 0));
    const bool close_ok = (std::fclose(file) == 0);
    file = nullptr;
    return flush_ok && sync_ok && close_ok;
  }
};

}  // namespace
}  // namespace vision

@interface TheiaFmp4SegmentDelegate : NSObject <AVAssetWriterDelegate>
- (instancetype)initWithSink:(std::shared_ptr<vision::SegmentFileSink>)sink;
@end

@implementation TheiaFmp4SegmentDelegate {
  std::shared_ptr<vision::SegmentFileSink> sink_;
}

- (instancetype)initWithSink:(std::shared_ptr<vision::SegmentFileSink>)sink {
  self = [super init];
  if (self) {
    sink_ = std::move(sink);
  }
  return self;
}

- (void)assetWriter:(AVAssetWriter*)writer
    didOutputSegmentData:(NSData*)segmentData
             segmentType:(AVAssetSegmentType)segmentType {
  (void)writer;
  @autoreleasepool {
    auto sink = sink_;
    if (!sink || !segmentData || segmentData.length == 0) return;
    std::lock_guard lock(sink->mu);
    if (!sink->file) return;
    const size_t len = static_cast<size_t>(segmentData.length);
    const size_t wrote = std::fwrite(segmentData.bytes, 1, len, sink->file);
    if (wrote != len || std::fflush(sink->file) != 0) {
      sink->write_failed.store(true, std::memory_order_release);
      return;
    }
    // Sync initialization segment (ftyp+moov) with F_FULLFSYNC and each
    // completed media fragment with fsync so every finished fragment survives
    // sudden robot power loss.
    const int fd = ::fileno(sink->file);
    if (segmentType == AVAssetSegmentTypeInitialization) {
      if (::fcntl(fd, F_FULLFSYNC) != 0) {
        (void)::fsync(fd);
      }
    } else {
      (void)::fsync(fd);
    }
    sink->bytes_written.fetch_add(wrote, std::memory_order_relaxed);
    sink->segments_written.fetch_add(1, std::memory_order_relaxed);
  }
}

@end

namespace vision {
namespace {

// 600 ticks/s divides 60, 50, 30, 25, 24, 20, 15, 12, 10, 6, and 5 fps cleanly.
constexpr int32_t kVideoTimescale = 600;
constexpr int64_t kBitsPerKilobit = 1000;
constexpr double kMinTargetFps = 1.0;
constexpr double kMaxTargetFps = 240.0;
constexpr double kMinFragmentIntervalS = 0.25;
constexpr double kMaxFragmentIntervalS = 30.0;
constexpr int kMinBitrateKbps = 100;
constexpr int kMaxBitrateKbps = 100'000;
// Bounded wait for VideoToolbox readyForMoreMediaData (2 ms x 25 = 50 ms).
constexpr int kReadyWaitMaxAttempts = 25;
constexpr int kReadyWaitStepMs = 2;
// Upper bound on AVAssetWriter finishWriting wait during Finalize().
constexpr int64_t kFinalizeTimeoutS = 15;

// Integer BT.601 YUV (limited range) -> RGB conversion coefficients (scaled by 256).
constexpr int kYuvYOffset = 16;
constexpr int kYuvUvOffset = 128;
constexpr int kYuvYScale = 298;
constexpr int kYuvRvScale = 409;
constexpr int kYuvGuScale = -100;
constexpr int kYuvGvScale = -208;
constexpr int kYuvBuScale = 516;
constexpr int kYuvRoundOffset = 128;
constexpr int kYuvShiftBits = 8;

inline uint8_t ClampByte(int v) noexcept {
  if (v < 0) return 0u;
  if (v > 255) return 255u;
  return static_cast<uint8_t>(v);
}

void ConvertRowToBgra(const uint8_t* src_row, uint32_t width,
                      PixelFormat format, uint8_t* dst_bgra) noexcept {
  switch (format) {
    case PixelFormat::kBgra8:
      std::memcpy(dst_bgra, src_row, static_cast<size_t>(width) * 4u);
      return;
    case PixelFormat::kBgr8:
      for (uint32_t x = 0; x < width; ++x) {
        dst_bgra[x * 4 + 0] = src_row[x * 3 + 0];
        dst_bgra[x * 4 + 1] = src_row[x * 3 + 1];
        dst_bgra[x * 4 + 2] = src_row[x * 3 + 2];
        dst_bgra[x * 4 + 3] = 255u;
      }
      return;
    case PixelFormat::kRgb8:
      for (uint32_t x = 0; x < width; ++x) {
        dst_bgra[x * 4 + 0] = src_row[x * 3 + 2];
        dst_bgra[x * 4 + 1] = src_row[x * 3 + 1];
        dst_bgra[x * 4 + 2] = src_row[x * 3 + 0];
        dst_bgra[x * 4 + 3] = 255u;
      }
      return;
    case PixelFormat::kGray8:
      for (uint32_t x = 0; x < width; ++x) {
        const uint8_t y = src_row[x];
        dst_bgra[x * 4 + 0] = y;
        dst_bgra[x * 4 + 1] = y;
        dst_bgra[x * 4 + 2] = y;
        dst_bgra[x * 4 + 3] = 255u;
      }
      return;
    case PixelFormat::kYuyv: {
      const uint32_t pairs = width / 2u;
      for (uint32_t p = 0; p < pairs; ++p) {
        const int y0 = static_cast<int>(src_row[p * 4 + 0]) - kYuvYOffset;
        const int u = static_cast<int>(src_row[p * 4 + 1]) - kYuvUvOffset;
        const int y1 = static_cast<int>(src_row[p * 4 + 2]) - kYuvYOffset;
        const int v = static_cast<int>(src_row[p * 4 + 3]) - kYuvUvOffset;

        const int r_off = kYuvRvScale * v + kYuvRoundOffset;
        const int g_off = kYuvGuScale * u + kYuvGvScale * v + kYuvRoundOffset;
        const int b_off = kYuvBuScale * u + kYuvRoundOffset;

        const int c0 = kYuvYScale * y0;
        const uint32_t x0 = p * 2u;
        dst_bgra[x0 * 4 + 0] = ClampByte((c0 + b_off) >> kYuvShiftBits);
        dst_bgra[x0 * 4 + 1] = ClampByte((c0 + g_off) >> kYuvShiftBits);
        dst_bgra[x0 * 4 + 2] = ClampByte((c0 + r_off) >> kYuvShiftBits);
        dst_bgra[x0 * 4 + 3] = 255u;

        const int c1 = kYuvYScale * y1;
        const uint32_t x1 = x0 + 1u;
        dst_bgra[x1 * 4 + 0] = ClampByte((c1 + b_off) >> kYuvShiftBits);
        dst_bgra[x1 * 4 + 1] = ClampByte((c1 + g_off) >> kYuvShiftBits);
        dst_bgra[x1 * 4 + 2] = ClampByte((c1 + r_off) >> kYuvShiftBits);
        dst_bgra[x1 * 4 + 3] = 255u;
      }
      if ((width & 1u) != 0u) {
        const uint32_t x = width - 1u;
        const uint8_t y = src_row[x * 2u];
        dst_bgra[x * 4 + 0] = y;
        dst_bgra[x * 4 + 1] = y;
        dst_bgra[x * 4 + 2] = y;
        dst_bgra[x * 4 + 3] = 255u;
      }
      return;
    }
  }
}

std::string NsErrorMessage(NSError* err, const char* fallback) {
  if (!err) return fallback;
  NSString* desc = err.localizedDescription;
  return desc ? std::string(desc.UTF8String) : std::string(fallback);
}

class MacOsVideoTrackWriter final : public VideoTrackWriter {
 public:
  MacOsVideoTrackWriter() = default;

  ~MacOsVideoTrackWriter() override {
    @autoreleasepool {
      if (open_ && !finalized_) {
        std::string ignored;
        (void)Finalize(&ignored);
      }
      if (sink_) {
        (void)sink_->Close();
      }
      adaptor_ = nil;
      input_ = nil;
      writer_ = nil;
      delegate_ = nil;
      sink_.reset();
    }
  }

  bool Open(const std::filesystem::path& path, uint32_t width, uint32_t height,
            double target_fps, int bitrate_kbps, double fragment_interval_s,
            std::string* error) override {
    @autoreleasepool {
      if (open_) {
        if (error) *error = "video track writer is already open";
        return false;
      }
      if (path.empty()) {
        if (error) *error = "video track output path is empty";
        return false;
      }
      uint32_t even_w = 0;
      uint32_t even_h = 0;
      if (!ComputeScaledEvenDimensions(width, height, 0, &even_w, &even_h)) {
        if (error) *error = "invalid video dimensions";
        return false;
      }
      if (!std::isfinite(target_fps) || target_fps < kMinTargetFps ||
          target_fps > kMaxTargetFps) {
        if (error) *error = "invalid target_fps for video track writer";
        return false;
      }
      if (!std::isfinite(fragment_interval_s) ||
          fragment_interval_s < kMinFragmentIntervalS ||
          fragment_interval_s > kMaxFragmentIntervalS) {
        if (error) *error = "invalid fragment_interval_s for video track writer";
        return false;
      }
      if (bitrate_kbps < kMinBitrateKbps || bitrate_kbps > kMaxBitrateKbps) {
        if (error) *error = "invalid bitrate_kbps for video track writer";
        return false;
      }

      std::error_code ec;
      if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
          if (error) {
            *error = "failed to create video parent directory: " + ec.message();
          }
          return false;
        }
      }

      FILE* out_file = std::fopen(path.string().c_str(), "wb");
      if (!out_file) {
        if (error) *error = "failed to open output MP4: " + path.string();
        return false;
      }
      auto unlink_partial = [&path]() noexcept {
        std::error_code rm_ec;
        std::filesystem::remove(path, rm_ec);
      };

      // Use CMAF-compliant segmented fMP4 output via AVAssetWriterDelegate so
      // an initialization segment (ftyp+moov) and independent moof+mdat
      // fragments flush incrementally to disk every fragment_interval_s.
      // Every completed fragment stays immediately browser-playable even on
      // sudden robot/coprocessor power loss.
      AVAssetWriter* writer =
          [[AVAssetWriter alloc] initWithContentType:UTTypeMPEG4Movie];
      if (!writer) {
        std::fclose(out_file);
        unlink_partial();
        if (error) *error = "AVAssetWriter initWithContentType failed";
        return false;
      }

      writer.outputFileTypeProfile = AVFileTypeProfileMPEG4CMAFCompliant;
      writer.preferredOutputSegmentInterval =
          CMTimeMakeWithSeconds(fragment_interval_s, kVideoTimescale);
      writer.initialSegmentStartTime = kCMTimeZero;

      auto sink = std::make_shared<SegmentFileSink>(out_file);
      frames_written_.store(0, std::memory_order_relaxed);

      TheiaFmp4SegmentDelegate* delegate =
          [[TheiaFmp4SegmentDelegate alloc] initWithSink:sink];
      writer.delegate = delegate;

      const int64_t avg_bitrate_bps =
          static_cast<int64_t>(bitrate_kbps) * kBitsPerKilobit;
      NSDictionary* compression = @{
        AVVideoAverageBitRateKey : @(avg_bitrate_bps),
        AVVideoProfileLevelKey : AVVideoProfileLevelH264MainAutoLevel,
        AVVideoAllowFrameReorderingKey : @NO,
        AVVideoMaxKeyFrameIntervalDurationKey : @(fragment_interval_s),
        AVVideoExpectedSourceFrameRateKey : @(target_fps),
      };
      NSDictionary* video_settings = @{
        AVVideoCodecKey : AVVideoCodecTypeH264,
        AVVideoWidthKey : @(even_w),
        AVVideoHeightKey : @(even_h),
        AVVideoCompressionPropertiesKey : compression,
      };

      if (![writer canApplyOutputSettings:video_settings
                             forMediaType:AVMediaTypeVideo]) {
        writer.delegate = nil;
        (void)sink->Close();
        unlink_partial();
        if (error) {
          *error = "AVAssetWriter rejected H.264 output settings";
        }
        return false;
      }

      AVAssetWriterInput* input =
          [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                             outputSettings:video_settings];
      input.expectsMediaDataInRealTime = YES;
      if (![writer canAddInput:input]) {
        writer.delegate = nil;
        (void)sink->Close();
        unlink_partial();
        if (error) *error = "AVAssetWriter cannot add video input";
        return false;
      }
      [writer addInput:input];

      NSDictionary* pb_attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferWidthKey : @(even_w),
        (id)kCVPixelBufferHeightKey : @(even_h),
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
      };
      AVAssetWriterInputPixelBufferAdaptor* adaptor =
          [AVAssetWriterInputPixelBufferAdaptor
              assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                         sourcePixelBufferAttributes:pb_attrs];

      if (![writer startWriting]) {
        (void)sink->Close();
        unlink_partial();
        if (error) {
          *error = "AVAssetWriter startWriting failed: " +
                   NsErrorMessage(writer.error, "unknown error");
        }
        return false;
      }
      [writer startSessionAtSourceTime:kCMTimeZero];

      path_ = path;
      sink_ = std::move(sink);
      output_width_ = even_w;
      output_height_ = even_h;
      writer_ = writer;
      delegate_ = delegate;
      input_ = input;
      adaptor_ = adaptor;
      open_ = true;
      finalized_ = false;
      has_first_frame_ = false;
      last_pts_ticks_ = 0;
      return true;
    }
  }

  bool WriteFrame(const Frame& frame, double pts_s,
                  std::string* error) override {
    @autoreleasepool {
      if (!open_ || finalized_ || !writer_ || !input_ || !adaptor_) {
        if (error) *error = "video track writer is not open";
        return false;
      }
      if (sink_ && sink_->write_failed.load(std::memory_order_acquire)) {
        if (error) *error = "disk I/O failure writing MP4 fragment";
        return false;
      }
      if (!frame.holds_image() || frame.data() == nullptr) {
        if (error) *error = "frame has no valid image payload";
        return false;
      }
      if (writer_.status == AVAssetWriterStatusFailed) {
        if (error) {
          *error = "AVAssetWriter failed: " +
                   NsErrorMessage(writer_.error, "unknown error");
        }
        return false;
      }

      // Briefly yield if VideoToolbox is finishing a fragment flush.
      for (int attempt = 0;
           attempt < kReadyWaitMaxAttempts && !input_.readyForMoreMediaData;
           ++attempt) {
        if (writer_.status == AVAssetWriterStatusFailed) {
          if (error) {
            *error = "AVAssetWriter failed while waiting for encoder: " +
                     NsErrorMessage(writer_.error, "unknown error");
          }
          return false;
        }
        std::this_thread::sleep_for(
            std::chrono::milliseconds(kReadyWaitStepMs));
      }
      if (!input_.readyForMoreMediaData) {
        if (error) *error = "encoder input backpressured (not ready)";
        return false;
      }

      CVPixelBufferRef pb = nullptr;
      CVPixelBufferPoolRef pool = adaptor_.pixelBufferPool;
      CVReturn cv_rc = kCVReturnError;
      if (pool != nullptr) {
        cv_rc = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool,
                                                   &pb);
      } else {
        NSDictionary* attrs = @{
          (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        cv_rc = CVPixelBufferCreate(
            kCFAllocatorDefault, output_width_, output_height_,
            kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attrs, &pb);
      }
      if (cv_rc != kCVReturnSuccess || pb == nullptr) {
        if (error) *error = "CVPixelBuffer allocation failed";
        return false;
      }

      const bool filled = FillPixelBuffer(frame, pb);
      if (!filled) {
        CVPixelBufferRelease(pb);
        if (error) *error = "failed to convert/scale frame into CVPixelBuffer";
        return false;
      }

      int64_t pts_ticks = 0;
      if (!has_first_frame_) {
        pts_ticks = 0;
      } else {
        const double safe_pts =
            (std::isfinite(pts_s) && pts_s > 0.0) ? pts_s : 0.0;
        pts_ticks =
            static_cast<int64_t>(std::llround(safe_pts * kVideoTimescale));
        if (pts_ticks <= last_pts_ticks_) {
          pts_ticks = last_pts_ticks_ + 1;
        }
      }
      const CMTime pts = CMTimeMake(pts_ticks, kVideoTimescale);
      const BOOL appended = [adaptor_ appendPixelBuffer:pb
                                    withPresentationTime:pts];
      CVPixelBufferRelease(pb);

      if (!appended) {
        if (error) {
          *error = "AVAssetWriter appendPixelBuffer failed: " +
                   NsErrorMessage(writer_.error, "unknown error");
        }
        return false;
      }

      has_first_frame_ = true;
      last_pts_ticks_ = pts_ticks;
      frames_written_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }

  bool Finalize(std::string* error) override {
    @autoreleasepool {
      if (!open_) return true;
      if (finalized_) return true;
      finalized_ = true;

      bool ok = true;
      if (writer_ && input_) {
        if (writer_.status == AVAssetWriterStatusWriting) {
          [input_ markAsFinished];
          dispatch_semaphore_t sem = dispatch_semaphore_create(0);
          [writer_ finishWritingWithCompletionHandler:^{
            dispatch_semaphore_signal(sem);
          }];
          const dispatch_time_t timeout = dispatch_time(
              DISPATCH_TIME_NOW, kFinalizeTimeoutS * NSEC_PER_SEC);
          if (dispatch_semaphore_wait(sem, timeout) != 0) {
            [writer_ cancelWriting];
            if (error) *error = "AVAssetWriter finishWriting timed out";
            ok = false;
          } else if (writer_.status != AVAssetWriterStatusCompleted) {
            if (error) {
              *error = "AVAssetWriter finishWriting failed: " +
                       NsErrorMessage(writer_.error, "unknown error");
            }
            ok = false;
          }
        } else if (writer_.status == AVAssetWriterStatusFailed) {
          if (error) {
            *error = "AVAssetWriter ended in failed state: " +
                     NsErrorMessage(writer_.error, "unknown error");
          }
          ok = false;
        }
      }

      if (sink_) {
        if (!sink_->Close() && ok) {
          if (error) *error = "failed to flush/close MP4 output file";
          ok = false;
        }
        if (sink_->write_failed.load(std::memory_order_acquire) && ok) {
          if (error) *error = "disk I/O failure during MP4 fragment write";
          ok = false;
        }
        final_bytes_written_.store(
            sink_->bytes_written.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
      }

      adaptor_ = nil;
      input_ = nil;
      writer_ = nil;
      delegate_ = nil;
      sink_.reset();
      open_ = false;
      return ok;
    }
  }

  uint32_t output_width() const noexcept override { return output_width_; }
  uint32_t output_height() const noexcept override { return output_height_; }
  uint64_t bytes_written() const noexcept override {
    if (sink_) {
      return sink_->bytes_written.load(std::memory_order_relaxed);
    }
    return final_bytes_written_.load(std::memory_order_relaxed);
  }
  uint64_t frames_written() const noexcept override {
    return frames_written_.load(std::memory_order_relaxed);
  }
  std::string codec_name() const override { return "h264_fmp4"; }
  std::string mime_type() const override { return "video/mp4"; }
  std::string file_extension() const override { return ".mp4"; }
  bool playable_in_browser() const noexcept override { return true; }

 private:

  bool FillPixelBuffer(const Frame& frame, CVPixelBufferRef pb) {
    if (CVPixelBufferLockBaseAddress(pb, 0) != kCVReturnSuccess) {
      return false;
    }
    uint8_t* dst_base =
        static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pb));
    const size_t dst_stride = CVPixelBufferGetBytesPerRow(pb);
    const uint32_t src_w = frame.width();
    const uint32_t src_h = frame.height();
    const uint32_t src_stride = frame.stride();
    const uint8_t* src_base = frame.data();

    bool ok = true;
    if (dst_base == nullptr ||
        dst_stride < static_cast<size_t>(output_width_) * 4u) {
      ok = false;
    } else if (src_w == output_width_ && src_h == output_height_) {
      for (uint32_t y = 0; y < output_height_; ++y) {
        const uint8_t* src_row = src_base + static_cast<size_t>(y) * src_stride;
        uint8_t* dst_row = dst_base + static_cast<size_t>(y) * dst_stride;
        ConvertRowToBgra(src_row, output_width_, frame.format(), dst_row);
      }
    } else {
      vImage_Buffer src_vimg{};
      if (frame.format() == PixelFormat::kBgra8) {
        src_vimg.data = const_cast<uint8_t*>(src_base);
        src_vimg.height = src_h;
        src_vimg.width = src_w;
        src_vimg.rowBytes = src_stride;
      } else {
        const size_t stage_row_bytes = static_cast<size_t>(src_w) * 4u;
        bgra_stage_.resize(stage_row_bytes * src_h);
        for (uint32_t y = 0; y < src_h; ++y) {
          const uint8_t* src_row =
              src_base + static_cast<size_t>(y) * src_stride;
          uint8_t* dst_row =
              bgra_stage_.data() + static_cast<size_t>(y) * stage_row_bytes;
          ConvertRowToBgra(src_row, src_w, frame.format(), dst_row);
        }
        src_vimg.data = bgra_stage_.data();
        src_vimg.height = src_h;
        src_vimg.width = src_w;
        src_vimg.rowBytes = stage_row_bytes;
      }

      vImage_Buffer dst_vimg{};
      dst_vimg.data = dst_base;
      dst_vimg.height = output_height_;
      dst_vimg.width = output_width_;
      dst_vimg.rowBytes = dst_stride;

      const vImage_Error err =
          vImageScale_ARGB8888(&src_vimg, &dst_vimg, nullptr, kvImageNoFlags);
      ok = (err == kvImageNoError);
    }

    CVPixelBufferUnlockBaseAddress(pb, 0);
    return ok;
  }

  std::filesystem::path path_;
  std::shared_ptr<SegmentFileSink> sink_;
  uint32_t output_width_{0};
  uint32_t output_height_{0};
  AVAssetWriter* writer_{nil};
  TheiaFmp4SegmentDelegate* delegate_{nil};
  AVAssetWriterInput* input_{nil};
  AVAssetWriterInputPixelBufferAdaptor* adaptor_{nil};
  std::vector<uint8_t> bgra_stage_;
  bool open_{false};
  bool finalized_{false};
  bool has_first_frame_{false};
  int64_t last_pts_ticks_{0};
  std::atomic<uint64_t> frames_written_{0};
  std::atomic<uint64_t> final_bytes_written_{0};
};

}  // namespace

std::unique_ptr<VideoTrackWriter> CreateDefaultVideoTrackWriter() {
  return std::make_unique<MacOsVideoTrackWriter>();
}

bool IsHardwareVideoEncoderAvailable() noexcept { return true; }

std::string DefaultVideoEncoderBackendName() { return "avfoundation_h264_fmp4"; }

std::string DefaultVideoFileExtension() { return ".mp4"; }

}  // namespace vision
