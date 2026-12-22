#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/time.hpp"

namespace vision::server {

// VIS2 binary WebSocket packet wire format (synchronized with web/src/types.ts).
inline constexpr uint32_t kVis2Magic = 0x32534956u;  // "VIS2" little-endian
inline constexpr uint32_t kVis2FlagThumb = 1u << 0;  // bit 0: downsampled thumbnail
inline constexpr uint32_t kVis2FlagJpeg = 1u << 1;   // bit 1: payload is JPEG-encoded
inline constexpr size_t kVis2HeaderBytes = 24;

// Little-endian uint32 field byte offsets inside the 24-byte VIS2 header.
inline constexpr size_t kVis2OffsetMagic = 0;
inline constexpr size_t kVis2OffsetFlags = 4;
inline constexpr size_t kVis2OffsetWidth = 8;
inline constexpr size_t kVis2OffsetHeight = 12;
inline constexpr size_t kVis2OffsetJsonLen = 16;
inline constexpr size_t kVis2OffsetPixelLen = 20;

static_assert(kVis2OffsetFlags == kVis2OffsetMagic + sizeof(uint32_t));
static_assert(kVis2OffsetWidth == kVis2OffsetFlags + sizeof(uint32_t));
static_assert(kVis2OffsetHeight == kVis2OffsetWidth + sizeof(uint32_t));
static_assert(kVis2OffsetJsonLen == kVis2OffsetHeight + sizeof(uint32_t));
static_assert(kVis2OffsetPixelLen == kVis2OffsetJsonLen + sizeof(uint32_t));
static_assert(kVis2OffsetPixelLen + sizeof(uint32_t) == kVis2HeaderBytes);

// Default sliding window for true post-encode WebSocket bitrate estimation (2 s).
inline constexpr int64_t kDefaultBitrateWindowNs = 2LL * vision::kNsPerS;

// Fast Gray8 image downsampler (box/bilinear-style sampling) for bandwidth-aware
// primary scaling and low-rate overview thumbnails.
void DownsampleGray8(const uint8_t* src, uint32_t src_w, uint32_t src_h,
                     uint32_t dst_w, uint32_t dst_h,
                     std::vector<uint8_t>& out);

// Encodes a VIS2 binary WebSocket packet:
//   [0..3]   magic     = 0x32534956 ("VIS2")
//   [4..7]   flags     = bit0: is_thumb, bit1: is_jpeg
//   [8..11]  width     = image pixel width
//   [12..15] height    = image pixel height
//   [16..19] json_len  = byte length of JSON metadata
//   [20..23] pixel_len = byte length of image payload (JPEG bytes or raw Gray8)
std::vector<uint8_t> EncodeVis2Packet(uint32_t flags, uint32_t width,
                                      uint32_t height,
                                      const std::string& json_meta,
                                      const uint8_t* payload,
                                      size_t payload_len);

// Decodes percent-encoded URI path segments (e.g. AVFoundation uniqueIDs),
// leaving literal '+' characters intact per RFC 3986.
std::string UrlDecodePath(std::string_view encoded);

// Decodes application/x-www-form-urlencoded query strings (percent-decoding
// plus '+' -> space).
std::string UrlDecodeQuery(std::string_view encoded);

// Backward-compatible alias for UrlDecodeQuery.
std::string UrlDecode(std::string_view encoded);

// Sliding-window bitrate estimator in kilobits per second (kbps) over TRUE
// post-encode wire bytes transmitted.
class RollingBitrateTracker {
 public:
  explicit RollingBitrateTracker(int64_t window_ns = kDefaultBitrateWindowNs)
      : window_ns_(window_ns) {}

  void RecordBytes(int64_t now_ns, size_t wire_bytes);
  double EstimateKbps(int64_t now_ns) const;
  void Clear();

 private:
  void Prune(int64_t now_ns);

  int64_t window_ns_;
  std::deque<std::pair<int64_t, size_t>> samples_;
};

// Closed-loop JPEG quality limit that settles browser video below the bandwidth
// cap, so quality degrades smoothly before the token bucket has to drop frames.
class AdaptiveJpegQuality {
 public:
  AdaptiveJpegQuality(double cap_kbps, int max_quality, int min_quality);
  // Returns the quality limit, or 0 when configured qualities need no limit.
  int Update(double stream_kbps, int64_t now_ns);

 private:
  double cap_kbps_;
  double max_quality_;
  double min_quality_;
  double quality_;
  int64_t last_update_ns_{0};
};

}  // namespace vision::server
