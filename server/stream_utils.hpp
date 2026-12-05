#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vision::server {

constexpr uint32_t kVis2Magic = 0x32534956u;  // "VIS2" little-endian
constexpr uint32_t kVis2FlagThumb = 1u << 0;  // bit 0: downsampled thumbnail
constexpr uint32_t kVis2FlagJpeg = 1u << 1;   // bit 1: payload is JPEG-encoded
constexpr size_t kVis2HeaderBytes = 24;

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

// Decodes percent-encoded URI path segments (e.g. AVFoundation uniqueIDs).
std::string UrlDecode(std::string_view encoded);

// Sliding-window bitrate estimator in kilobits per second (kbps) over TRUE
// post-encode wire bytes transmitted.
class RollingBitrateTracker {
 public:
  explicit RollingBitrateTracker(int64_t window_ns = 2'000'000'000LL)
      : window_ns_(window_ns) {}

  void RecordBytes(int64_t now_ns, size_t wire_bytes);
  double EstimateKbps(int64_t now_ns) const;
  void Clear();

 private:
  void Prune(int64_t now_ns);

  int64_t window_ns_;
  std::deque<std::pair<int64_t, size_t>> samples_;
};

}  // namespace vision::server
