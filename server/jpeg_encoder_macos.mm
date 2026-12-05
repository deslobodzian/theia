#include "server/jpeg_encoder.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <cstring>

namespace vision::server {

bool EncodeGray8Jpeg(const uint8_t* gray, uint32_t width, uint32_t height,
                     int quality, std::vector<uint8_t>& out) {
  out.clear();
  if (!gray || width == 0 || height == 0) return false;

  @autoreleasepool {
    const double q =
        std::clamp(static_cast<double>(quality), 10.0, 100.0) / 100.0;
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
        width, height, /*bitsPerComponent=*/8, /*bitsPerPixel=*/8,
        /*bytesPerRow=*/width, cs, kCGBitmapByteOrderDefault, provider,
        /*decode=*/nullptr, /*shouldInterpolate=*/false,
        kCGRenderingIntentDefault);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    if (!img) return false;

    NSMutableData* dst_data = [NSMutableData dataWithCapacity:nbytes / 8 + 1024];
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

    if (!ok || dst_data.length < 4) return false;
    out.resize(dst_data.length);
    std::memcpy(out.data(), dst_data.bytes, dst_data.length);
    return true;
  }
}

}  // namespace vision::server
