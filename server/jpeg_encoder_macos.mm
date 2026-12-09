#include "server/jpeg_encoder.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <cstring>

namespace vision::server {
namespace {

constexpr size_t kGray8BitsPerComponent = 8;
constexpr size_t kGray8BitsPerPixel = 8;
constexpr size_t kEstimatedJpegCompressionDivisor = 8;
constexpr size_t kEstimatedJpegHeaderOverheadBytes = 1024;
// Minimum valid JPEG stream length (2-byte SOI + 2-byte EOI).
constexpr size_t kMinValidJpegBytes = 4;

}  // namespace

bool EncodeGray8Jpeg(const uint8_t* gray, uint32_t width, uint32_t height,
                     int quality, std::vector<uint8_t>& out) {
  out.clear();
  if (!gray || width == 0 || height == 0) return false;

  @autoreleasepool {
    const double q =
        std::clamp(static_cast<double>(quality),
                   static_cast<double>(kMinJpegQuality),
                   static_cast<double>(kMaxJpegQuality)) /
        static_cast<double>(kMaxJpegQuality);
    const size_t nbytes = static_cast<size_t>(width) * height;

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    if (!cs) return false;

    CGDataProviderRef provider =
        CGDataProviderCreateWithData(nullptr, gray, nbytes, nullptr);
    if (!provider) {
      CGColorSpaceRelease(cs);
      return false;
    }

    CGImageRef img = CGImageCreate(
        width, height, /*bitsPerComponent=*/kGray8BitsPerComponent,
        /*bitsPerPixel=*/kGray8BitsPerPixel, /*bytesPerRow=*/width, cs,
        kCGBitmapByteOrderDefault, provider, /*decode=*/nullptr,
        /*shouldInterpolate=*/false, kCGRenderingIntentDefault);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    if (!img) return false;

    NSMutableData* dst_data = [NSMutableData
        dataWithCapacity:nbytes / kEstimatedJpegCompressionDivisor +
                         kEstimatedJpegHeaderOverheadBytes];
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)dst_data, CFSTR("public.jpeg"), 1, nullptr);
    if (!dest) {
      CGImageRelease(img);
      return false;
    }

    NSDictionary* opts = @{
      (__bridge NSString*)kCGImageDestinationLossyCompressionQuality : @(q),
    };
    CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)opts);
    const bool ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);

    if (!ok || dst_data.length < kMinValidJpegBytes) return false;
    out.resize(dst_data.length);
    std::memcpy(out.data(), dst_data.bytes, dst_data.length);
    return true;
  }
}

}  // namespace vision::server
