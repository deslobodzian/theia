#include "core/backends/coreml_ml_backend.hpp"

#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/backends/ml_postprocess.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

constexpr uint64_t kFnv1aOffsetBasis64 = 14695981039346656037ULL;
constexpr uint64_t kFnv1aPrime64 = 1099511628211ULL;
constexpr size_t kMaxTensorOutputElements = 64u * 1024u * 1024u;  // 64M elems cap
constexpr int kMaxEmbeddedLabels = 4096;
constexpr float kMaxPixelByteFloat = 255.0f;
constexpr size_t kBgraBytesPerPixel = 4u;
constexpr uint8_t kOpaqueAlphaByte = 255u;
constexpr uint8_t kBgraToArgbPermute[4] = {3u, 2u, 1u, 0u};

OSType ResolveInputPixelBufferFormat(OSType constraint_fmt) noexcept {
  if (constraint_fmt == kCVPixelFormatType_OneComponent8) {
    return kCVPixelFormatType_OneComponent8;
  }
  if (constraint_fmt == kCVPixelFormatType_32ARGB) {
    return kCVPixelFormatType_32ARGB;
  }
  return kCVPixelFormatType_32BGRA;
}

CVPixelBufferPoolRef CreateReusablePixelBufferPool(int width, int height,
                                                   OSType pb_fmt) {
  if (width <= 0 || height <= 0) return nullptr;
  NSDictionary* pb_attrs = @{
    (id)kCVPixelBufferPixelFormatTypeKey : @(pb_fmt),
    (id)kCVPixelBufferWidthKey : @(width),
    (id)kCVPixelBufferHeightKey : @(height),
    (id)kCVPixelBufferCGImageCompatibilityKey : @YES,
    (id)kCVPixelBufferCGBitmapContextCompatibilityKey : @YES,
    (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
  };
  CVPixelBufferPoolRef pool = nullptr;
  if (CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr,
                              (__bridge CFDictionaryRef)pb_attrs,
                              &pool) != kCVReturnSuccess) {
    return nullptr;
  }
  return pool;
}

// Fast hardware-vectorized (Accelerate/vImage) resize from BGRA8 Frame directly
// into an IOSurface-backed BGRA/ARGB CVPixelBuffer with zero intermediate copy.
bool FillPixelBufferFromBgra8VImage(const Frame& frame, int dst_w, int dst_h,
                                    MlResizeMode mode, bool want_argb,
                                    uint8_t* dst_base, size_t dst_bpr,
                                    MlLetterboxTransform* tf_out) {
  if (!dst_base || dst_w <= 0 || dst_h <= 0 ||
      frame.format() != PixelFormat::kBgra8) {
    return false;
  }
  const MlLetterboxTransform tf = ComputeMlLetterboxTransform(
      frame.width(), frame.height(), dst_w, dst_h, mode);
  if (tf_out) *tf_out = tf;

  int roi_x = 0;
  int roi_y = 0;
  int roi_w = dst_w;
  int roi_h = dst_h;
  if (mode == MlResizeMode::kLetterbox) {
    roi_x = std::clamp(static_cast<int>(std::lround(tf.pad_x_px)), 0, dst_w - 1);
    roi_y = std::clamp(static_cast<int>(std::lround(tf.pad_y_px)), 0, dst_h - 1);
    roi_w = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(frame.width()) * tf.scale_x)),
        1, dst_w - roi_x);
    roi_h = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(frame.height()) * tf.scale_y)),
        1, dst_h - roi_y);
  }

  vImage_Buffer dst_full{
      .data = dst_base,
      .height = static_cast<vImagePixelCount>(dst_h),
      .width = static_cast<vImagePixelCount>(dst_w),
      .rowBytes = dst_bpr,
  };
  if (roi_w < dst_w || roi_h < dst_h) {
    const Pixel_8888 pad_bgra = {kMlLetterboxPadValue, kMlLetterboxPadValue,
                                 kMlLetterboxPadValue, kOpaqueAlphaByte};
    if (vImageBufferFill_ARGB8888(&dst_full, pad_bgra, kvImageNoFlags) !=
        kvImageNoError) {
      return false;
    }
  }

  vImage_Buffer src_vb{
      .data = const_cast<uint8_t*>(frame.data()),
      .height = static_cast<vImagePixelCount>(frame.height()),
      .width = static_cast<vImagePixelCount>(frame.width()),
      .rowBytes = static_cast<size_t>(frame.stride()),
  };
  vImage_Buffer dst_roi{
      .data = dst_base + static_cast<size_t>(roi_y) * dst_bpr +
              static_cast<size_t>(roi_x) * kBgraBytesPerPixel,
      .height = static_cast<vImagePixelCount>(roi_h),
      .width = static_cast<vImagePixelCount>(roi_w),
      .rowBytes = dst_bpr,
  };
  if (static_cast<uint32_t>(roi_w) == frame.width() &&
      static_cast<uint32_t>(roi_h) == frame.height()) {
    const size_t row_bytes = static_cast<size_t>(roi_w) * kBgraBytesPerPixel;
    for (int y = 0; y < roi_h; ++y) {
      std::memcpy(static_cast<uint8_t*>(dst_roi.data) +
                      static_cast<size_t>(y) * dst_bpr,
                  frame.data() + static_cast<size_t>(y) * frame.stride(),
                  row_bytes);
    }
  } else if (vImageScale_ARGB8888(&src_vb, &dst_roi, nullptr,
                                  kvImageEdgeExtend) != kvImageNoError) {
    return false;
  }

  if (want_argb) {
    if (vImagePermuteChannels_ARGB8888(&dst_full, &dst_full, kBgraToArgbPermute,
                                       kvImageNoFlags) != kvImageNoError) {
      return false;
    }
  }
  return true;
}

std::string ToLowerCopy(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

uint64_t HashStringFnv1a(std::string_view s) noexcept {
  uint64_t h = kFnv1aOffsetBasis64;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= kFnv1aPrime64;
  }
  return h;
}

std::string Hex64(uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(v));
  return std::string(buf);
}

MLComputeUnits ToAppleComputeUnits(MlComputeUnits units) {
  switch (units) {
    case MlComputeUnits::kAll:
      return MLComputeUnitsAll;
    case MlComputeUnits::kCpuAndNeuralEngine:
      return MLComputeUnitsCPUAndNeuralEngine;
    case MlComputeUnits::kCpuAndGpu:
      return MLComputeUnitsCPUAndGPU;
    case MlComputeUnits::kCpuOnly:
      return MLComputeUnitsCPUOnly;
  }
  return MLComputeUnitsAll;
}

MlDType FromAppleDataType(MLMultiArrayDataType dt) {
  switch (dt) {
    case MLMultiArrayDataTypeFloat16:
      return MlDType::kFloat16;
    case MLMultiArrayDataTypeInt32:
      return MlDType::kInt32;
    case MLMultiArrayDataTypeFloat32:
    case MLMultiArrayDataTypeDouble:
    default:
      return MlDType::kFloat32;
  }
}

void PopulateImageConstraintDescriptor(MLImageConstraint* ic,
                                       MlTensorDescriptor* td) {
  if (!ic || !td) return;
  const OSType fmt = ic.pixelFormatType;
  int64_t channels = 3;
  MlDType dtype = MlDType::kUInt8;
  if (fmt == kCVPixelFormatType_OneComponent8) {
    channels = 1;
    dtype = MlDType::kUInt8;
  } else if (fmt == kCVPixelFormatType_OneComponent16Half ||
             fmt == kCVPixelFormatType_DepthFloat16 ||
             fmt == kCVPixelFormatType_DisparityFloat16) {
    channels = 1;
    dtype = MlDType::kFloat16;
  } else if (fmt == kCVPixelFormatType_OneComponent32Float ||
             fmt == kCVPixelFormatType_DepthFloat32 ||
             fmt == kCVPixelFormatType_DisparityFloat32) {
    channels = 1;
    dtype = MlDType::kFloat32;
  }
  td->dtype = dtype;
  td->shape = {1, channels, static_cast<int64_t>(ic.pixelsHigh),
               static_cast<int64_t>(ic.pixelsWide)};
}

std::string NsErrorToString(NSError* err) {
  if (!err) return "unknown CoreML error";
  NSString* desc = [err localizedDescription];
  return desc ? std::string([desc UTF8String]) : "unknown CoreML error";
}

// Parses embedded class labels from CoreML model metadata (standard classLabels
// array or Ultralytics creator-defined "names" / "classes" strings).
std::vector<std::string> ExtractEmbeddedLabels(MLModelDescription* desc) {
  std::vector<std::string> labels;
  if (!desc) return labels;

  if (desc.classLabels && desc.classLabels.count > 0) {
    labels.reserve(desc.classLabels.count);
    for (id item in desc.classLabels) {
      if ([item isKindOfClass:[NSString class]]) {
        labels.emplace_back([(NSString*)item UTF8String]);
      } else if ([item isKindOfClass:[NSNumber class]]) {
        labels.emplace_back([[(NSNumber*)item stringValue] UTF8String]);
      }
    }
    if (!labels.empty()) return labels;
  }

  NSDictionary* user_meta = desc.metadata[MLModelCreatorDefinedKey];
  if (![user_meta isKindOfClass:[NSDictionary class]]) return labels;

  id names_obj = user_meta[@"names"];
  if ([names_obj isKindOfClass:[NSString class]]) {
    std::string raw([(NSString*)names_obj UTF8String]);
    // Ultralytics often stores Python dict syntax: {0: 'person', 1: 'ball'}
    std::string json_like = raw;
    std::replace(json_like.begin(), json_like.end(), '\'', '"');
    try {
      auto parsed = nlohmann::json::parse(json_like);
      if (parsed.is_array()) {
        for (const auto& el : parsed) {
          if (el.is_string()) labels.push_back(el.get<std::string>());
        }
        return labels;
      }
    } catch (...) {
      // Fallback: manual key: 'value' extraction for unquoted integer keys.
      std::map<int, std::string> by_id;
      size_t pos = 0;
      while (pos < raw.size()) {
        while (pos < raw.size() && !std::isdigit(static_cast<unsigned char>(raw[pos]))) {
          ++pos;
        }
        if (pos >= raw.size()) break;
        size_t id_end = pos;
        while (id_end < raw.size() &&
               std::isdigit(static_cast<unsigned char>(raw[id_end]))) {
          ++id_end;
        }
        int cid = -1;
        const auto parsed =
            std::from_chars(raw.data() + pos, raw.data() + id_end, cid);
        pos = id_end;
        while (pos < raw.size() && raw[pos] != '\'' && raw[pos] != '"') ++pos;
        if (pos >= raw.size()) break;
        const char quote = raw[pos++];
        const size_t val_start = pos;
        while (pos < raw.size() && raw[pos] != quote) ++pos;
        if (parsed.ec == std::errc{} && parsed.ptr == raw.data() + id_end &&
            cid >= 0 && cid < kMaxEmbeddedLabels && pos > val_start) {
          by_id[cid] = raw.substr(val_start, pos - val_start);
        }
        if (pos < raw.size()) ++pos;
      }
      if (!by_id.empty()) {
        const int max_id = by_id.rbegin()->first;
        if (max_id >= 0 && max_id < kMaxEmbeddedLabels) {
          labels.resize(static_cast<size_t>(max_id + 1));
          for (const auto& [cid, name] : by_id) {
            if (cid >= 0) labels[static_cast<size_t>(cid)] = name;
          }
          return labels;
        }
      }
    }
  }

  id classes_obj = user_meta[@"classes"];
  if ([classes_obj isKindOfClass:[NSString class]]) {
    std::istringstream iss([(NSString*)classes_obj UTF8String]);
    std::string token;
    while (std::getline(iss, token, ',')) {
      const size_t b = token.find_first_not_of(" \t\r\n");
      const size_t e = token.find_last_not_of(" \t\r\n");
      if (b != std::string::npos && e != std::string::npos) {
        labels.push_back(token.substr(b, e - b + 1));
      }
    }
  }
  return labels;
}

// Copies a potentially strided MLMultiArray into a contiguous FP32 vector.
bool CopyMultiArrayToFloat(MLMultiArray* arr, std::vector<int64_t>* shape_out,
                           std::vector<float>* data_out, std::string* error) {
  if (!arr || !shape_out || !data_out) return false;
  const NSUInteger rank = arr.shape.count;
  shape_out->clear();
  shape_out->reserve(rank);
  std::vector<int64_t> strides;
  strides.reserve(rank);

  size_t total = 1;
  for (NSUInteger i = 0; i < rank; ++i) {
    const int64_t dim = [arr.shape[i] longLongValue];
    const int64_t st = [arr.strides[i] longLongValue];
    shape_out->push_back(dim);
    strides.push_back(st);
    if (dim < 0 || st < 0) {
      if (error) *error = "CoreML MLMultiArray has negative shape or stride";
      return false;
    }
    if (dim == 0) {
      total = 0;
    } else if (total > 0) {
      if (total > kMaxTensorOutputElements / static_cast<size_t>(dim)) {
        if (error) *error = "CoreML MLMultiArray exceeds element safety cap";
        return false;
      }
      total *= static_cast<size_t>(dim);
    }
  }

  ResizeMlFloatBuffer(data_out, total);
  if (total == 0) return true;

  // Check if contiguous row-major for fast bulk copy.
  bool contiguous = true;
  int64_t expected_stride = 1;
  for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
    if ((*shape_out)[static_cast<size_t>(i)] > 1 &&
        strides[static_cast<size_t>(i)] != expected_stride) {
      contiguous = false;
      break;
    }
    expected_stride *= (*shape_out)[static_cast<size_t>(i)];
  }

  const MLMultiArrayDataType dt = arr.dataType;
  __block bool copy_ok = true;
  auto read_block = ^(const void* bytes) {
    if (!bytes) {
      copy_ok = false;
      return;
    }
    bool local_ok = true;
    auto read_elem = [&](size_t offset) -> float {
      switch (dt) {
        case MLMultiArrayDataTypeFloat32:
          return static_cast<const float*>(bytes)[offset];
        case MLMultiArrayDataTypeFloat16:
          return static_cast<float>(
              static_cast<const __fp16*>(bytes)[offset]);
        case MLMultiArrayDataTypeDouble:
          return static_cast<float>(static_cast<const double*>(bytes)[offset]);
        case MLMultiArrayDataTypeInt32:
          return static_cast<float>(
              static_cast<const int32_t*>(bytes)[offset]);
        default:
          local_ok = false;
          return 0.0f;
      }
    };

    if (contiguous) {
      if (dt == MLMultiArrayDataTypeFloat32) {
        std::memcpy(data_out->data(), bytes, total * sizeof(float));
      } else if (dt == MLMultiArrayDataTypeFloat16) {
        vImage_Buffer src_16f{
            .data = const_cast<void*>(bytes),
            .height = 1,
            .width = static_cast<vImagePixelCount>(total),
            .rowBytes = total * sizeof(__fp16),
        };
        vImage_Buffer dst_32f{
            .data = data_out->data(),
            .height = 1,
            .width = static_cast<vImagePixelCount>(total),
            .rowBytes = total * sizeof(float),
        };
        if (vImageConvert_Planar16FtoPlanarF(&src_16f, &dst_32f,
                                             kvImageNoFlags) !=
            kvImageNoError) {
          const auto* src_fp16 = static_cast<const __fp16*>(bytes);
          for (size_t i = 0; i < total; ++i) {
            (*data_out)[i] = static_cast<float>(src_fp16[i]);
          }
        }
      } else {
        for (size_t i = 0; i < total; ++i) {
          (*data_out)[i] = read_elem(i);
        }
      }
      copy_ok = local_ok;
      return;
    }

    // General N-D strided copy (important for padded ANE MLMultiArrays).
    std::vector<int64_t> coords(rank, 0);
    for (size_t out_idx = 0; out_idx < total; ++out_idx) {
      size_t src_off = 0;
      for (NSUInteger d = 0; d < rank; ++d) {
        src_off += static_cast<size_t>(coords[d] * strides[d]);
      }
      (*data_out)[out_idx] = read_elem(src_off);
      for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        ++coords[static_cast<size_t>(d)];
        if (coords[static_cast<size_t>(d)] <
            (*shape_out)[static_cast<size_t>(d)]) {
          break;
        }
        coords[static_cast<size_t>(d)] = 0;
      }
    }
    copy_ok = local_ok;
  };

  if ([arr respondsToSelector:@selector(getBytesWithHandler:)]) {
    [arr getBytesWithHandler:^(const void* bytes, NSInteger /*size*/) {
      read_block(bytes);
    }];
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    read_block(arr.dataPointer);
#pragma clang diagnostic pop
  }

  if (!copy_ok) {
    if (error) *error = "unsupported CoreML MLMultiArray data type";
    return false;
  }
  return true;
}

// Extracts an image output (e.g. DepthAnything v2 CoreML CVPixelBuffer) into a
// 3D [1, H, W] float32 MlTensor.
bool CopyPixelBufferOutputToTensor(CVPixelBufferRef pb, std::string name,
                                   MlTensor* out, std::string* error) {
  if (!pb || !out) return false;
  const size_t w = CVPixelBufferGetWidth(pb);
  const size_t h = CVPixelBufferGetHeight(pb);
  if (w == 0 || h == 0 || w > kMaxMlInputDimensionPx ||
      h > kMaxMlInputDimensionPx) {
    if (error) *error = "CoreML output pixel buffer has invalid dimensions";
    return false;
  }
  const OSType fmt = CVPixelBufferGetPixelFormatType(pb);
  if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) !=
      kCVReturnSuccess) {
    if (error) *error = "failed to lock CoreML output CVPixelBuffer";
    return false;
  }

  const uint8_t* base =
      static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(pb));
  const size_t bpr = CVPixelBufferGetBytesPerRow(pb);

  MlTensor tensor;
  tensor.name = std::move(name);
  tensor.dtype = MlDType::kFloat32;
  tensor.shape = {1, static_cast<int64_t>(h), static_cast<int64_t>(w)};
  ResizeMlFloatBuffer(&tensor.float_data, w * h);

  bool ok = (base != nullptr);
  if (ok) {
    if (fmt == kCVPixelFormatType_OneComponent32Float ||
        fmt == kCVPixelFormatType_DepthFloat32 ||
        fmt == kCVPixelFormatType_DisparityFloat32) {
      for (size_t y = 0; y < h; ++y) {
        const float* row = reinterpret_cast<const float*>(base + y * bpr);
        std::memcpy(tensor.float_data.data() + y * w, row, w * sizeof(float));
      }
    } else if (fmt == kCVPixelFormatType_OneComponent16Half ||
               fmt == kCVPixelFormatType_DepthFloat16 ||
               fmt == kCVPixelFormatType_DisparityFloat16) {
      vImage_Buffer src_16f{
          .data = const_cast<uint8_t*>(base),
          .height = static_cast<vImagePixelCount>(h),
          .width = static_cast<vImagePixelCount>(w),
          .rowBytes = bpr,
      };
      vImage_Buffer dst_32f{
          .data = tensor.float_data.data(),
          .height = static_cast<vImagePixelCount>(h),
          .width = static_cast<vImagePixelCount>(w),
          .rowBytes = w * sizeof(float),
      };
      if (vImageConvert_Planar16FtoPlanarF(&src_16f, &dst_32f,
                                           kvImageNoFlags) != kvImageNoError) {
        for (size_t y = 0; y < h; ++y) {
          const __fp16* row = reinterpret_cast<const __fp16*>(base + y * bpr);
          float* dst = tensor.float_data.data() + y * w;
          for (size_t x = 0; x < w; ++x) {
            dst[x] = static_cast<float>(row[x]);
          }
        }
      }
    } else if (fmt == kCVPixelFormatType_OneComponent8) {
      for (size_t y = 0; y < h; ++y) {
        const uint8_t* row = base + y * bpr;
        float* dst = tensor.float_data.data() + y * w;
        for (size_t x = 0; x < w; ++x) {
          dst[x] = static_cast<float>(row[x]) / kMaxPixelByteFloat;
        }
      }
    } else if (fmt == kCVPixelFormatType_32BGRA ||
               fmt == kCVPixelFormatType_32ARGB) {
      const bool is_bgra = (fmt == kCVPixelFormatType_32BGRA);
      for (size_t y = 0; y < h; ++y) {
        const uint8_t* row = base + y * bpr;
        float* dst = tensor.float_data.data() + y * w;
        for (size_t x = 0; x < w; ++x) {
          const uint8_t* p = row + x * 4;
          const uint32_t r = is_bgra ? p[2] : p[1];
          const uint32_t g = is_bgra ? p[1] : p[2];
          const uint32_t b = is_bgra ? p[0] : p[3];
          dst[x] = static_cast<float>(RgbToLumaBt601(r, g, b)) /
                   kMaxPixelByteFloat;
        }
      }
    } else {
      ok = false;
      if (error) {
        *error = "unsupported CoreML output CVPixelBuffer pixel format";
      }
    }
  }

  CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
  if (!ok) return false;
  *out = std::move(tensor);
  return true;
}

// Writes a contiguous float32 tensor into a CoreML MLMultiArray (Float32 or
// Float16), respecting CoreML strides.
MLMultiArray* CreateMultiArrayFromFloat(const std::vector<float>& src,
                                        NSArray<NSNumber*>* shape,
                                        MLMultiArrayDataType dt,
                                        std::string* error) {
  MLMultiArrayDataType target_dt =
      (dt == MLMultiArrayDataTypeFloat16) ? MLMultiArrayDataTypeFloat16
                                          : MLMultiArrayDataTypeFloat32;
  NSError* ns_err = nil;
  MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:shape
                                                 dataType:target_dt
                                                    error:&ns_err];
  if (!arr) {
    if (error) *error = "failed to allocate CoreML MLMultiArray: " + NsErrorToString(ns_err);
    return nil;
  }

  const NSUInteger rank = arr.shape.count;
  std::vector<int64_t> dims(rank, 0);
  std::vector<int64_t> strides(rank, 0);
  bool contiguous = true;
  int64_t expected_stride = 1;
  for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
    dims[static_cast<size_t>(i)] = [arr.shape[static_cast<NSUInteger>(i)] longLongValue];
    strides[static_cast<size_t>(i)] = [arr.strides[static_cast<NSUInteger>(i)] longLongValue];
    if (dims[static_cast<size_t>(i)] > 1 &&
        strides[static_cast<size_t>(i)] != expected_stride) {
      contiguous = false;
    }
    expected_stride *= dims[static_cast<size_t>(i)];
  }

  auto write_block = ^(void* bytes) {
    if (!bytes) return;
    if (contiguous) {
      if (target_dt == MLMultiArrayDataTypeFloat32) {
        std::memcpy(bytes, src.data(), src.size() * sizeof(float));
      } else {
        vImage_Buffer src_32f{
            .data = const_cast<float*>(src.data()),
            .height = 1,
            .width = static_cast<vImagePixelCount>(src.size()),
            .rowBytes = src.size() * sizeof(float),
        };
        vImage_Buffer dst_16f{
            .data = bytes,
            .height = 1,
            .width = static_cast<vImagePixelCount>(src.size()),
            .rowBytes = src.size() * sizeof(__fp16),
        };
        if (vImageConvert_PlanarFtoPlanar16F(&src_32f, &dst_16f,
                                             kvImageNoFlags) !=
            kvImageNoError) {
          auto* dst = static_cast<__fp16*>(bytes);
          for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<__fp16>(src[i]);
          }
        }
      }
      return;
    }

    std::vector<int64_t> coords(rank, 0);
    for (size_t i = 0; i < src.size(); ++i) {
      size_t dst_off = 0;
      for (NSUInteger d = 0; d < rank; ++d) {
        dst_off += static_cast<size_t>(coords[d] * strides[d]);
      }
      if (target_dt == MLMultiArrayDataTypeFloat32) {
        static_cast<float*>(bytes)[dst_off] = src[i];
      } else {
        static_cast<__fp16*>(bytes)[dst_off] = static_cast<__fp16>(src[i]);
      }
      for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        ++coords[static_cast<size_t>(d)];
        if (coords[static_cast<size_t>(d)] < dims[static_cast<size_t>(d)]) {
          break;
        }
        coords[static_cast<size_t>(d)] = 0;
      }
    }
  };

  if ([arr respondsToSelector:@selector(getMutableBytesWithHandler:)]) {
    [arr getMutableBytesWithHandler:^(void* mutableBytes, NSInteger /*size*/,
                                      NSArray<NSNumber*>* /*strides*/) {
      write_block(mutableBytes);
    }];
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    write_block(arr.dataPointer);
#pragma clang diagnostic pop
  }
  return arr;
}

class CoreMlTensorSession final : public MlTensorSession {
 public:
  CoreMlTensorSession() = default;
  ~CoreMlTensorSession() override {
    if (pixel_buf_pool_) {
      CVPixelBufferPoolRelease(pixel_buf_pool_);
      pixel_buf_pool_ = nullptr;
    }
  }

  std::string name() const override { return "coreml"; }
  std::string runtime() const override { return "coreml"; }

  bool Load(const MlModelSpec& spec, std::string* error) override {
    @autoreleasepool {
      if (spec.model_path.empty()) {
        if (error) *error = "CoreML: model_path must not be empty";
        return false;
      }
      MlComputeUnits units = MlComputeUnits::kAll;
      if (!ParseMlComputeUnits(spec.compute_units, &units)) {
        if (error) {
          *error = "CoreML: invalid compute_units '" + spec.compute_units + "'";
        }
        return false;
      }
      MlResizeMode resize_mode = MlResizeMode::kLetterbox;
      if (!ParseMlResizeMode(spec.resize_mode, &resize_mode)) {
        if (error) {
          *error = "CoreML: invalid resize_mode '" + spec.resize_mode + "'";
        }
        return false;
      }

      std::filesystem::path resolved_path;
      if (!ResolveMlModelPath(spec.model_path, &resolved_path, error)) {
        return false;
      }
      std::error_code ec;
      if (!std::filesystem::exists(resolved_path, ec) || ec) {
        if (error) {
          *error = "CoreML: model path does not exist: " +
                   resolved_path.string();
        }
        return false;
      }

      const std::string ext = ToLowerCopy(resolved_path.extension().string());
      if (ext != ".mlmodelc" && ext != ".mlpackage" && ext != ".mlmodel") {
        if (error) {
          *error = "CoreML: unsupported model extension '" + ext +
                   "' (expected .mlmodelc, .mlpackage, or .mlmodel)";
        }
        return false;
      }

      NSURL* load_url = nil;
      bool loaded_from_cache = false;
      std::filesystem::path cached_mlmodelc;
      std::filesystem::path cache_root;
      std::string cache_key;

      auto compile_into_cache = [&](NSURL** out_url, std::string* err_out) -> bool {
        NSURL* src_url = [NSURL
            fileURLWithPath:[NSString
                                stringWithUTF8String:resolved_path.c_str()]];
        NSError* compile_err = nil;
        NSURL* compiled_tmp =
            [MLModel compileModelAtURL:src_url error:&compile_err];
        if (!compiled_tmp) {
          if (err_out) {
            *err_out = "CoreML: failed to compile model '" +
                       resolved_path.string() +
                       "': " + NsErrorToString(compile_err);
          }
          return false;
        }
        // Stage inside `cache_root` on the same filesystem, then atomically
        // `::rename()` into `cached_mlmodelc` so concurrent readers never see
        // a partially copied `.mlmodelc` directory.
        static std::atomic<uint64_t> compile_seq{0};
        const uint64_t seq = compile_seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path staged =
            cache_root / (".tmp_" + cache_key + "_" + std::to_string(::getpid()) +
                          "_" + std::to_string(seq) + ".mlmodelc");
        NSFileManager* fm = [NSFileManager defaultManager];
        NSURL* staged_url = [NSURL
            fileURLWithPath:[NSString stringWithUTF8String:staged.c_str()]];
        NSError* move_err = nil;
        if ([fm moveItemAtURL:compiled_tmp toURL:staged_url error:&move_err]) {
          if (::rename(staged.c_str(), cached_mlmodelc.c_str()) == 0) {
            *out_url = [NSURL
                fileURLWithPath:[NSString stringWithUTF8String:
                                              cached_mlmodelc.c_str()]];
            return true;
          }
          // If another thread/process populated `cached_mlmodelc` first, clean
          // up our duplicate staging dir and load the shared cache entry.
          std::error_code rm_ec;
          if (std::filesystem::exists(cached_mlmodelc, rm_ec) && !rm_ec) {
            std::filesystem::remove_all(staged, rm_ec);
            *out_url = [NSURL
                fileURLWithPath:[NSString stringWithUTF8String:
                                              cached_mlmodelc.c_str()]];
            return true;
          }
          // Otherwise `compiled_tmp` was already moved to `staged_url`; load
          // directly from `staged_url` so we never hand back a deleted path.
          *out_url = staged_url;
          return true;
        }
        // Fallback if move into `cache_root` failed: load from CoreML's temp output.
        *out_url = compiled_tmp;
        return true;
      };

      if (ext == ".mlmodelc") {
        load_url = [NSURL
            fileURLWithPath:[NSString
                                stringWithUTF8String:resolved_path.c_str()]];
      } else {
        // Compile .mlpackage or .mlmodel once and cache by path + mtime
        // (including inner model.mlmodel mtime for .mlpackage directories).
        auto mtime = std::filesystem::last_write_time(resolved_path, ec);
        const int64_t mtime_ticks =
            ec ? 0 : static_cast<int64_t>(mtime.time_since_epoch().count());
        int64_t inner_mtime_ticks = 0;
        if (ext == ".mlpackage") {
          std::error_code inner_ec;
          const std::filesystem::path inner_model =
              resolved_path / "Data" / "com.apple.CoreML" / "model.mlmodel";
          auto inner_mtime =
              std::filesystem::last_write_time(inner_model, inner_ec);
          if (!inner_ec) {
            inner_mtime_ticks =
                static_cast<int64_t>(inner_mtime.time_since_epoch().count());
          }
        }
        cache_key = Hex64(HashStringFnv1a(
            resolved_path.string() + "|" + std::to_string(mtime_ticks) + "|" +
            std::to_string(inner_mtime_ticks)));
        cache_root = ResolveCoreMlCacheDirectory();
        cached_mlmodelc = cache_root / (cache_key + ".mlmodelc");

        if (std::filesystem::exists(cached_mlmodelc, ec) && !ec) {
          loaded_from_cache = true;
          load_url = [NSURL
              fileURLWithPath:[NSString
                                  stringWithUTF8String:cached_mlmodelc.c_str()]];
        } else {
          if (!compile_into_cache(&load_url, error)) {
            return false;
          }
        }
      }

      MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
      cfg.computeUnits = ToAppleComputeUnits(units);

      NSError* load_err = nil;
      MLModel* loaded_model = [MLModel modelWithContentsOfURL:load_url
                                                configuration:cfg
                                                        error:&load_err];
      if (!loaded_model && loaded_from_cache && !cached_mlmodelc.empty()) {
        // Recover automatically once from a corrupt cached `.mlmodelc`.
        std::error_code rm_ec;
        std::filesystem::remove_all(cached_mlmodelc, rm_ec);
        NSURL* retry_url = nil;
        std::string recompile_err;
        if (compile_into_cache(&retry_url, &recompile_err) && retry_url) {
          load_err = nil;
          loaded_model = [MLModel modelWithContentsOfURL:retry_url
                                           configuration:cfg
                                                   error:&load_err];
        }
      }
      if (!loaded_model) {
        if (error) {
          *error = "CoreML: failed to load model '" + resolved_path.string() +
                   "': " + NsErrorToString(load_err);
        }
        return false;
      }

      MLModelDescription* desc = loaded_model.modelDescription;
      NSDictionary<NSString*, MLFeatureDescription*>* inputs =
          desc.inputDescriptionsByName;
      NSDictionary<NSString*, MLFeatureDescription*>* outputs =
          desc.outputDescriptionsByName;

      // Locate primary input feature (explicit name, or first image/multiarray).
      NSString* chosen_input_name = nil;
      MLFeatureDescription* chosen_input = nil;
      if (!spec.input_name.empty()) {
        NSString* key = [NSString stringWithUTF8String:spec.input_name.c_str()];
        chosen_input = inputs[key];
        if (!chosen_input) {
          if (error) {
            *error = "CoreML: input feature '" + spec.input_name +
                     "' not found in model";
          }
          return false;
        }
        chosen_input_name = key;
      } else {
        for (NSString* key in inputs) {
          MLFeatureDescription* fd = inputs[key];
          if (fd.type == MLFeatureTypeImage) {
            chosen_input_name = key;
            chosen_input = fd;
            break;
          }
        }
        if (!chosen_input) {
          for (NSString* key in inputs) {
            MLFeatureDescription* fd = inputs[key];
            if (fd.type == MLFeatureTypeMultiArray) {
              chosen_input_name = key;
              chosen_input = fd;
              break;
            }
          }
        }
      }

      if (!chosen_input ||
          (chosen_input.type != MLFeatureTypeImage &&
           chosen_input.type != MLFeatureTypeMultiArray)) {
        if (error) {
          *error =
              "CoreML: model has no supported Image or MultiArray input feature";
        }
        return false;
      }

      InputBinding binding;
      binding.feature_name = std::string([chosen_input_name UTF8String]);
      binding.is_image = (chosen_input.type == MLFeatureTypeImage);
      binding.resize_mode = resize_mode;
      binding.width = spec.input_width;
      binding.height = spec.input_height;

      if (binding.is_image) {
        MLImageConstraint* ic = chosen_input.imageConstraint;
        if (ic && ic.pixelsWide > 0 && ic.pixelsHigh > 0) {
          binding.width = static_cast<int>(ic.pixelsWide);
          binding.height = static_cast<int>(ic.pixelsHigh);
          binding.image_pixel_format = ic.pixelFormatType;
        } else {
          binding.image_pixel_format = kCVPixelFormatType_32BGRA;
        }
      } else {
        MLMultiArrayConstraint* mc = chosen_input.multiArrayConstraint;
        binding.array_data_type =
            mc ? mc.dataType : MLMultiArrayDataTypeFloat32;
        if (mc && mc.shape.count == 4) {
          const int64_t d1 = [mc.shape[1] longLongValue];
          const int64_t d2 = [mc.shape[2] longLongValue];
          const int64_t d3 = [mc.shape[3] longLongValue];
          if (d1 == 3) {
            binding.nchw = true;
            if (d2 > 0) binding.height = static_cast<int>(d2);
            if (d3 > 0) binding.width = static_cast<int>(d3);
          } else if (d3 == 3) {
            binding.nchw = false;
            if (d1 > 0) binding.height = static_cast<int>(d1);
            if (d2 > 0) binding.width = static_cast<int>(d2);
          } else {
            binding.nchw = true;
          }
        } else if (mc && mc.shape.count == 3) {
          const int64_t d0 = [mc.shape[0] longLongValue];
          const int64_t d1 = [mc.shape[1] longLongValue];
          const int64_t d2 = [mc.shape[2] longLongValue];
          binding.rank3 = true;
          if (d0 == 3) {
            binding.nchw = true;
            if (d1 > 0) binding.height = static_cast<int>(d1);
            if (d2 > 0) binding.width = static_cast<int>(d2);
          } else {
            binding.nchw = false;
            if (d0 > 0) binding.height = static_cast<int>(d0);
            if (d1 > 0) binding.width = static_cast<int>(d1);
          }
        }
      }

      // Check for optional CoreML NMS threshold inputs (common on Ultralytics
      // CoreML NMS exports: iouThreshold / confidenceThreshold).
      binding.has_iou_input = (inputs[@"iouThreshold"] != nil);
      binding.has_conf_input = (inputs[@"confidenceThreshold"] != nil);

      MlModelMeta meta;
      meta.active_compute_units = std::string(MlComputeUnitsToString(units));
      meta.embedded_labels = ExtractEmbeddedLabels(desc);
      meta.resolved_model_path = resolved_path.string();
      for (NSString* key in inputs) {
        MLFeatureDescription* fd = inputs[key];
        MlTensorDescriptor td;
        td.name = std::string([key UTF8String]);
        td.is_image = (fd.type == MLFeatureTypeImage);
        if (fd.type == MLFeatureTypeImage && fd.imageConstraint) {
          PopulateImageConstraintDescriptor(fd.imageConstraint, &td);
        } else if (fd.type == MLFeatureTypeMultiArray &&
                   fd.multiArrayConstraint) {
          td.dtype = FromAppleDataType(fd.multiArrayConstraint.dataType);
          for (NSNumber* dim in fd.multiArrayConstraint.shape) {
            td.shape.push_back([dim longLongValue]);
          }
        }
        meta.inputs.push_back(std::move(td));
      }
      for (NSString* key in outputs) {
        MLFeatureDescription* fd = outputs[key];
        MlTensorDescriptor td;
        td.name = std::string([key UTF8String]);
        td.is_image = (fd.type == MLFeatureTypeImage);
        if (fd.type == MLFeatureTypeImage && fd.imageConstraint) {
          PopulateImageConstraintDescriptor(fd.imageConstraint, &td);
        } else if (fd.type == MLFeatureTypeMultiArray &&
                   fd.multiArrayConstraint) {
          td.dtype = FromAppleDataType(fd.multiArrayConstraint.dataType);
          for (NSNumber* dim in fd.multiArrayConstraint.shape) {
            td.shape.push_back([dim longLongValue]);
          }
        }
        meta.outputs.push_back(std::move(td));
      }

      CVPixelBufferPoolRef new_pool = nullptr;
      if (binding.is_image) {
        new_pool = CreateReusablePixelBufferPool(
            binding.width, binding.height,
            ResolveInputPixelBufferFormat(binding.image_pixel_format));
      }

      CVPixelBufferPoolRef old_pool = nullptr;
      {
        std::lock_guard lock(mu_);
        model_ = loaded_model;
        spec_ = spec;
        binding_ = std::move(binding);
        meta_ = std::move(meta);
        old_pool = pixel_buf_pool_;
        pixel_buf_pool_ = new_pool;
      }
      if (old_pool) CVPixelBufferPoolRelease(old_pool);
      return true;
    }
  }

  bool Run(const Frame& frame, MlTensorOutput* out,
           std::string* error) override {
    if (!out) return false;
    out->tensors.clear();
    out->native_detections.clear();
    out->infer_time_us = 0.0;
    if (!frame.holds_image()) {
      if (error) *error = "CoreML: invalid or empty frame";
      return false;
    }

    MLModel* model = nil;
    MlModelSpec spec_copy;
    InputBinding binding_copy;
    CVPixelBufferPoolRef pool_ref = nullptr;
    {
      std::lock_guard lock(mu_);
      model = model_;
      spec_copy = spec_;
      binding_copy = binding_;
      if (pixel_buf_pool_) {
        pool_ref = CVPixelBufferPoolRetain(pixel_buf_pool_);
      }
    }
    auto release_pool = [&]() {
      if (pool_ref) {
        CVPixelBufferPoolRelease(pool_ref);
        pool_ref = nullptr;
      }
    };
    if (!model) {
      release_pool();
      if (error) *error = "CoreML: model not loaded";
      return false;
    }

    @autoreleasepool {
      const int64_t t0 = steady_now_ns();
      NSMutableDictionary<NSString*, id>* feature_dict =
          [NSMutableDictionary dictionary];
      NSString* input_key =
          [NSString stringWithUTF8String:binding_copy.feature_name.c_str()];

      CVPixelBufferRef pixel_buf = nullptr;
      auto cleanup = [&]() {
        if (pixel_buf) {
          CVPixelBufferRelease(pixel_buf);
          pixel_buf = nullptr;
        }
        release_pool();
      };

      if (binding_copy.is_image) {
        const bool want_gray =
            (binding_copy.image_pixel_format ==
             kCVPixelFormatType_OneComponent8);
        const bool want_argb =
            (binding_copy.image_pixel_format == kCVPixelFormatType_32ARGB);
        const OSType pb_fmt =
            ResolveInputPixelBufferFormat(binding_copy.image_pixel_format);

        CVReturn cv_ret = kCVReturnError;
        if (pool_ref) {
          cv_ret = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault,
                                                      pool_ref, &pixel_buf);
        }
        if (cv_ret != kCVReturnSuccess || !pixel_buf) {
          NSDictionary* attrs = @{
            (id)kCVPixelBufferCGImageCompatibilityKey : @YES,
            (id)kCVPixelBufferCGBitmapContextCompatibilityKey : @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
          };
          cv_ret = CVPixelBufferCreate(
              kCFAllocatorDefault, static_cast<size_t>(binding_copy.width),
              static_cast<size_t>(binding_copy.height), pb_fmt,
              (__bridge CFDictionaryRef)attrs, &pixel_buf);
        }
        if (cv_ret != kCVReturnSuccess || !pixel_buf) {
          cleanup();
          if (error) *error = "CoreML: CVPixelBufferCreate failed";
          return false;
        }
        if (CVPixelBufferLockBaseAddress(pixel_buf, 0) != kCVReturnSuccess) {
          cleanup();
          if (error) *error = "CoreML: CVPixelBufferLockBaseAddress failed";
          return false;
        }
        uint8_t* dst_base =
            static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pixel_buf));
        const size_t dst_bpr = CVPixelBufferGetBytesPerRow(pixel_buf);
        const size_t min_row_bytes =
            static_cast<size_t>(binding_copy.width) *
            (want_gray ? 1u : kBgraBytesPerPixel);
        if (!dst_base || dst_bpr < min_row_bytes) {
          CVPixelBufferUnlockBaseAddress(pixel_buf, 0);
          cleanup();
          if (error) {
            *error = "CoreML: locked CVPixelBuffer has null base or undersized stride";
          }
          return false;
        }

        bool filled_fast = false;
        if (!want_gray && frame.format() == PixelFormat::kBgra8) {
          filled_fast = FillPixelBufferFromBgra8VImage(
              frame, binding_copy.width, binding_copy.height,
              binding_copy.resize_mode, want_argb, dst_base, dst_bpr,
              &out->transform);
        }
        if (!filled_fast) {
          std::vector<uint8_t> bgra;
          if (!PreprocessFrameToBgra8(frame, binding_copy.width,
                                      binding_copy.height,
                                      binding_copy.resize_mode, &bgra,
                                      &out->transform, error)) {
            CVPixelBufferUnlockBaseAddress(pixel_buf, 0);
            cleanup();
            return false;
          }
          const size_t w = static_cast<size_t>(binding_copy.width);
          const size_t h = static_cast<size_t>(binding_copy.height);
          if (want_gray) {
            for (size_t y = 0; y < h; ++y) {
              uint8_t* dst = dst_base + y * dst_bpr;
              const uint8_t* src = bgra.data() + y * w * kBgraBytesPerPixel;
              for (size_t x = 0; x < w; ++x) {
                const uint8_t* p = src + x * kBgraBytesPerPixel;
                dst[x] = RgbToLumaBt601(p[2], p[1], p[0]);
              }
            }
          } else if (want_argb) {
            vImage_Buffer src_vb{
                .data = bgra.data(),
                .height = static_cast<vImagePixelCount>(h),
                .width = static_cast<vImagePixelCount>(w),
                .rowBytes = w * kBgraBytesPerPixel,
            };
            vImage_Buffer dst_vb{
                .data = dst_base,
                .height = static_cast<vImagePixelCount>(h),
                .width = static_cast<vImagePixelCount>(w),
                .rowBytes = dst_bpr,
            };
            if (vImagePermuteChannels_ARGB8888(&src_vb, &dst_vb,
                                               kBgraToArgbPermute,
                                               kvImageNoFlags) != kvImageNoError) {
              for (size_t y = 0; y < h; ++y) {
                uint8_t* dst = dst_base + y * dst_bpr;
                const uint8_t* src = bgra.data() + y * w * kBgraBytesPerPixel;
                for (size_t x = 0; x < w; ++x) {
                  const uint8_t* p = src + x * kBgraBytesPerPixel;
                  uint8_t* q = dst + x * kBgraBytesPerPixel;
                  q[0] = p[3];
                  q[1] = p[2];
                  q[2] = p[1];
                  q[3] = p[0];
                }
              }
            }
          } else {
            for (size_t y = 0; y < h; ++y) {
              std::memcpy(dst_base + y * dst_bpr,
                          bgra.data() + y * w * kBgraBytesPerPixel,
                          w * kBgraBytesPerPixel);
            }
          }
        }
        CVPixelBufferUnlockBaseAddress(pixel_buf, 0);
        feature_dict[input_key] =
            [MLFeatureValue featureValueWithPixelBuffer:pixel_buf];
      } else {
        std::vector<float> tensor_vals;
        if (!PreprocessFrameToFloatTensor(
                frame, binding_copy.width, binding_copy.height,
                binding_copy.resize_mode, spec_copy.norm_mean,
                spec_copy.norm_std, spec_copy.bgr_input, binding_copy.nchw,
                &tensor_vals, &out->transform, error)) {
          cleanup();
          return false;
        }
        NSArray<NSNumber*>* shape = nil;
        if (binding_copy.rank3) {
          shape = binding_copy.nchw
                      ? @[ @3, @(binding_copy.height), @(binding_copy.width) ]
                      : @[ @(binding_copy.height), @(binding_copy.width), @3 ];
        } else {
          shape = binding_copy.nchw
                      ? @[
                          @1, @3, @(binding_copy.height), @(binding_copy.width)
                        ]
                      : @[
                          @1, @(binding_copy.height), @(binding_copy.width), @3
                        ];
        }
        MLMultiArray* input_arr = CreateMultiArrayFromFloat(
            tensor_vals, shape, binding_copy.array_data_type, error);
        if (!input_arr) {
          cleanup();
          return false;
        }
        feature_dict[input_key] =
            [MLFeatureValue featureValueWithMultiArray:input_arr];
      }

      if (binding_copy.has_iou_input) {
        feature_dict[@"iouThreshold"] =
            [MLFeatureValue featureValueWithDouble:spec_copy.nms_iou_threshold];
      }
      if (binding_copy.has_conf_input) {
        feature_dict[@"confidenceThreshold"] = [MLFeatureValue
            featureValueWithDouble:spec_copy.confidence_threshold];
      }

      NSError* prov_err = nil;
      MLDictionaryFeatureProvider* provider =
          [[MLDictionaryFeatureProvider alloc]
              initWithDictionary:feature_dict
                           error:&prov_err];
      if (!provider) {
        cleanup();
        if (error) {
          *error = "CoreML: failed to build input features: " +
                   NsErrorToString(prov_err);
        }
        return false;
      }

      NSError* pred_err = nil;
      id<MLFeatureProvider> prediction = [model predictionFromFeatures:provider
                                                                 error:&pred_err];
      cleanup();

      if (!prediction) {
        if (error) {
          *error = "CoreML: prediction failed: " + NsErrorToString(pred_err);
        }
        return false;
      }

      // Deterministic output ordering by feature name.
      NSArray<NSString*>* sorted_names =
          [[prediction.featureNames allObjects]
              sortedArrayUsingSelector:@selector(compare:)];
      for (NSString* fname in sorted_names) {
        MLFeatureValue* fv = [prediction featureValueForName:fname];
        if (!fv) continue;
        std::string cpp_name([fname UTF8String]);
        if (fv.type == MLFeatureTypeMultiArray && fv.multiArrayValue) {
          MlTensor t;
          t.name = std::move(cpp_name);
          t.dtype = FromAppleDataType(fv.multiArrayValue.dataType);
          if (!CopyMultiArrayToFloat(fv.multiArrayValue, &t.shape,
                                     &t.float_data, error)) {
            return false;
          }
          out->tensors.push_back(std::move(t));
        } else if (fv.type == MLFeatureTypeImage && fv.imageBufferValue) {
          MlTensor t;
          if (!CopyPixelBufferOutputToTensor(fv.imageBufferValue,
                                             std::move(cpp_name), &t, error)) {
            return false;
          }
          out->tensors.push_back(std::move(t));
        }
      }

      const int64_t t1 = steady_now_ns();
      out->infer_time_us =
          static_cast<double>(std::max<int64_t>(0, t1 - t0)) /
          static_cast<double>(kNsPerUs);
      return true;
    }
  }

  MlModelMeta Metadata() const override {
    std::lock_guard lock(mu_);
    return meta_;
  }

 private:
  struct InputBinding {
    std::string feature_name;
    bool is_image{true};
    bool nchw{true};
    bool rank3{false};
    int width{kDefaultMlInputWidthPx};
    int height{kDefaultMlInputHeightPx};
    OSType image_pixel_format{kCVPixelFormatType_32BGRA};
    MLMultiArrayDataType array_data_type{MLMultiArrayDataTypeFloat32};
    MlResizeMode resize_mode{MlResizeMode::kLetterbox};
    bool has_iou_input{false};
    bool has_conf_input{false};
  };

  mutable std::mutex mu_;
  MLModel* model_{nil};
  CVPixelBufferPoolRef pixel_buf_pool_{nullptr};
  MlModelSpec spec_{};
  InputBinding binding_{};
  MlModelMeta meta_{};
};

}  // namespace

bool IsCoreMlBackendAvailable() noexcept { return true; }

std::unique_ptr<MlTensorSession> CreateCoreMlTensorSession() {
  return std::make_unique<CoreMlTensorSession>();
}

}  // namespace vision
