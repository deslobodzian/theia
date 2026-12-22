#include "server/stream_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vision::server {
namespace {

// Downsample ratio threshold above which 4-corner box averaging is used instead
// of pixel-center nearest-neighbor sampling.
constexpr double kBoxDownsampleMinRatio = 1.5;
constexpr double kPixelCenterOffset = 0.5;
constexpr uint32_t kBoxAvgRoundBias = 2u;
constexpr unsigned kBoxAvgShiftBits = 2u;

// Closed-loop JPEG quality controller bounds: lower quality above 75% of the
// bandwidth cap and restore it below 60% so the hysteresis deadband prevents
// oscillation. Updates wait for the rolling bitrate window to reflect the
// previous change, and a single update never cuts quality by more than half.
constexpr double kQualityLowerAboveRatio = 0.75;
constexpr double kQualityRaiseBelowRatio = 0.60;
constexpr double kMaxQualityCutRatio = 0.5;
constexpr double kQualityRaiseStep = 2.0;
constexpr int64_t kQualityUpdateIntervalNs = 500LL * vision::kNsPerMs;
// Caps this small cannot carry default-quality frames, so start at half.
constexpr double kLowCapKbps = 250.0;
constexpr double kLowCapStartRatio = 0.5;

// Bitrate estimation smoothing floors and unit conversion factors.
constexpr double kMinBitrateSpanS = 0.25;
constexpr double kMinBitrateDenomS = 0.5;
constexpr double kBitsPerByte = 8.0;
constexpr double kBitsPerKilobit = 1000.0;

int HexVal(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

void PutLe32(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

}  // namespace

void DownsampleGray8(const uint8_t* src, uint32_t src_w, uint32_t src_h,
                     uint32_t dst_w, uint32_t dst_h,
                     std::vector<uint8_t>& out) {
  if (!src || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0) {
    out.clear();
    return;
  }
  const size_t dst_size = static_cast<size_t>(dst_w) * dst_h;
  out.resize(dst_size);
  if (src_w == dst_w && src_h == dst_h) {
    std::memcpy(out.data(), src, dst_size);
    return;
  }

  const double sx_step = static_cast<double>(src_w) / static_cast<double>(dst_w);
  const double sy_step = static_cast<double>(src_h) / static_cast<double>(dst_h);
  const bool use_box =
      (sx_step >= kBoxDownsampleMinRatio && sy_step >= kBoxDownsampleMinRatio);

  for (uint32_t dy = 0; dy < dst_h; ++dy) {
    uint8_t* dst_row = out.data() + static_cast<size_t>(dy) * dst_w;
    if (use_box) {
      const uint32_t sy0 =
          std::min(src_h - 1, static_cast<uint32_t>(dy * sy_step));
      const uint32_t sy1 = std::min(
          src_h, std::max(sy0 + 1, static_cast<uint32_t>((dy + 1) * sy_step)));
      for (uint32_t dx = 0; dx < dst_w; ++dx) {
        const uint32_t sx0 =
            std::min(src_w - 1, static_cast<uint32_t>(dx * sx_step));
        const uint32_t sx1 = std::min(
            src_w,
            std::max(sx0 + 1, static_cast<uint32_t>((dx + 1) * sx_step)));
        const uint32_t sy_b = sy1 - 1;
        const uint32_t sx_b = sx1 - 1;
        const uint32_t sum =
            static_cast<uint32_t>(src[static_cast<size_t>(sy0) * src_w + sx0]) +
            static_cast<uint32_t>(
                src[static_cast<size_t>(sy0) * src_w + sx_b]) +
            static_cast<uint32_t>(
                src[static_cast<size_t>(sy_b) * src_w + sx0]) +
            static_cast<uint32_t>(
                src[static_cast<size_t>(sy_b) * src_w + sx_b]);
        dst_row[dx] =
            static_cast<uint8_t>((sum + kBoxAvgRoundBias) >> kBoxAvgShiftBits);
      }
    } else {
      const uint32_t sy = std::min(
          src_h - 1,
          static_cast<uint32_t>((dy + kPixelCenterOffset) * sy_step));
      const uint8_t* src_row = src + static_cast<size_t>(sy) * src_w;
      for (uint32_t dx = 0; dx < dst_w; ++dx) {
        const uint32_t sx = std::min(
            src_w - 1,
            static_cast<uint32_t>((dx + kPixelCenterOffset) * sx_step));
        dst_row[dx] = src_row[sx];
      }
    }
  }
}

std::vector<uint8_t> EncodeVis2Packet(uint32_t flags, uint32_t width,
                                      uint32_t height,
                                      const std::string& json_meta,
                                      const uint8_t* payload,
                                      size_t payload_len) {
  const uint32_t jlen = static_cast<uint32_t>(json_meta.size());
  const uint32_t plen = (payload && payload_len > 0)
                            ? static_cast<uint32_t>(payload_len)
                            : 0u;
  std::vector<uint8_t> pkt(kVis2HeaderBytes + jlen + plen);
  PutLe32(pkt.data() + kVis2OffsetMagic, kVis2Magic);
  PutLe32(pkt.data() + kVis2OffsetFlags, flags);
  PutLe32(pkt.data() + kVis2OffsetWidth, width);
  PutLe32(pkt.data() + kVis2OffsetHeight, height);
  PutLe32(pkt.data() + kVis2OffsetJsonLen, jlen);
  PutLe32(pkt.data() + kVis2OffsetPixelLen, plen);
  if (jlen > 0) {
    std::memcpy(pkt.data() + kVis2HeaderBytes, json_meta.data(), jlen);
  }
  if (plen > 0) {
    std::memcpy(pkt.data() + kVis2HeaderBytes + jlen, payload, plen);
  }
  return pkt;
}

namespace {

std::string UrlDecodeImpl(std::string_view encoded, bool plus_as_space) {
  std::string out;
  out.reserve(encoded.size());
  for (size_t i = 0; i < encoded.size(); ++i) {
    if (encoded[i] == '%' && i + 2 < encoded.size()) {
      const int hi = HexVal(encoded[i + 1]);
      const int lo = HexVal(encoded[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
        continue;
      }
    } else if (plus_as_space && encoded[i] == '+') {
      out.push_back(' ');
      continue;
    }
    out.push_back(encoded[i]);
  }
  return out;
}

}  // namespace

std::string UrlDecodePath(std::string_view encoded) {
  return UrlDecodeImpl(encoded, /*plus_as_space=*/false);
}

std::string UrlDecodeQuery(std::string_view encoded) {
  return UrlDecodeImpl(encoded, /*plus_as_space=*/true);
}

std::string UrlDecode(std::string_view encoded) {
  return UrlDecodeQuery(encoded);
}

void RollingBitrateTracker::RecordBytes(int64_t now_ns, size_t wire_bytes) {
  Prune(now_ns);
  samples_.emplace_back(now_ns, wire_bytes);
}

double RollingBitrateTracker::EstimateKbps(int64_t now_ns) const {
  if (samples_.empty()) return 0.0;
  size_t total_bytes = 0;
  int64_t oldest_ns = now_ns;
  const int64_t cutoff = now_ns - window_ns_;
  for (const auto& [ts, bytes] : samples_) {
    if (ts >= cutoff) {
      total_bytes += bytes;
      if (ts < oldest_ns) oldest_ns = ts;
    }
  }
  if (total_bytes == 0) return 0.0;
  const double span_s = std::max(
      kMinBitrateSpanS,
      static_cast<double>(now_ns - oldest_ns) * vision::kSecondsPerNs);
  const double window_s = static_cast<double>(window_ns_) * vision::kSecondsPerNs;
  const double denom_s = std::min(window_s, std::max(span_s, kMinBitrateDenomS));
  return (static_cast<double>(total_bytes) * kBitsPerByte) /
         (denom_s * kBitsPerKilobit);
}

void RollingBitrateTracker::Clear() { samples_.clear(); }

AdaptiveJpegQuality::AdaptiveJpegQuality(double cap_kbps, int max_quality,
                                         int min_quality)
    : cap_kbps_(std::isfinite(cap_kbps) && cap_kbps > 0.0 ? cap_kbps : 0.0),
      max_quality_(static_cast<double>(std::max(1, max_quality))),
      min_quality_(static_cast<double>(
          std::clamp(min_quality, 1, std::max(1, max_quality)))),
      quality_(cap_kbps_ > 0.0 && cap_kbps_ <= kLowCapKbps
                   ? std::max(min_quality_, max_quality_ * kLowCapStartRatio)
                   : max_quality_) {}

int AdaptiveJpegQuality::Update(double stream_kbps, int64_t now_ns) {
  if (cap_kbps_ <= 0.0) return 0;
  if (std::isnan(stream_kbps) || stream_kbps < 0.0) {
    return quality_ >= max_quality_ ? 0 : static_cast<int>(quality_);
  }
  if (last_update_ns_ == 0 || now_ns < last_update_ns_) {
    last_update_ns_ = now_ns;
  } else if (now_ns - last_update_ns_ >= kQualityUpdateIntervalNs) {
    last_update_ns_ = now_ns;
    if (stream_kbps > cap_kbps_ * kQualityLowerAboveRatio) {
      quality_ *= std::clamp(cap_kbps_ * kQualityLowerAboveRatio / stream_kbps,
                             kMaxQualityCutRatio, 1.0);
    } else if (stream_kbps < cap_kbps_ * kQualityRaiseBelowRatio) {
      quality_ += kQualityRaiseStep;
    }
    quality_ = std::clamp(quality_, min_quality_, max_quality_);
  }
  return quality_ >= max_quality_ ? 0 : static_cast<int>(quality_);
}

void RollingBitrateTracker::Prune(int64_t now_ns) {
  const int64_t cutoff = now_ns - window_ns_;
  while (!samples_.empty() && samples_.front().first < cutoff) {
    samples_.pop_front();
  }
}

}  // namespace vision::server
