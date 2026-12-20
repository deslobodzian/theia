#include "core/backends/color_blob_stage.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vision {
namespace {

constexpr int kByteChannelMax = 255;
// Integer BT.601 studio-swing YUV -> RGB fixed-point coefficients (>> 8).
constexpr int kYuvLumaOffset = 16;
constexpr int kYuvChromaOffset = 128;
constexpr int kYuvCoeffY = 298;
constexpr int kYuvCoeffRV = 409;
constexpr int kYuvCoeffGU = 100;
constexpr int kYuvCoeffGV = 208;
constexpr int kYuvCoeffBU = 516;
constexpr int kYuvRoundBias = 128;
constexpr unsigned kYuvShiftBits = 8u;
// HSV hue sector width (360 deg / 6 sectors = 60 deg).
constexpr double kHsvSectorDeg = 60.0;
constexpr uint8_t kMaskUnvisited = 1;
constexpr uint8_t kMaskVisited = 2;

uint8_t ClampU8(int v) noexcept {
  return static_cast<uint8_t>(std::clamp(v, 0, kByteChannelMax));
}

void ReadRgbPixel(const uint8_t* row, uint32_t x, size_t row_bytes,
                  PixelFormat fmt, uint8_t& r, uint8_t& g,
                  uint8_t& b) noexcept {
  switch (fmt) {
    case PixelFormat::kGray8: {
      const uint8_t y = row[x];
      r = y;
      g = y;
      b = y;
      break;
    }
    case PixelFormat::kRgb8: {
      r = row[x * 3 + 0];
      g = row[x * 3 + 1];
      b = row[x * 3 + 2];
      break;
    }
    case PixelFormat::kBgr8: {
      b = row[x * 3 + 0];
      g = row[x * 3 + 1];
      r = row[x * 3 + 2];
      break;
    }
    case PixelFormat::kBgra8: {
      b = row[x * 4 + 0];
      g = row[x * 4 + 1];
      r = row[x * 4 + 2];
      break;
    }
    case PixelFormat::kYuyv: {
      const size_t pair_x = static_cast<size_t>(x & ~1u) * 2u;
      const int y = static_cast<int>(row[static_cast<size_t>(x) * 2u]);
      // Odd-width YUYV rows have a trailing 2-byte unpaired pixel without a
      // full 4-byte [Y0 U Y1 V] macropixel. Reuse the adjacent complete pair's
      // chroma when available, or neutral chroma for 1-px-wide frames.
      int u = 0;
      int v = 0;
      if (pair_x + 3u < row_bytes) {
        u = static_cast<int>(row[pair_x + 1u]) - kYuvChromaOffset;
        v = static_cast<int>(row[pair_x + 3u]) - kYuvChromaOffset;
      } else if (pair_x >= 4u) {
        const size_t prev_pair = pair_x - 4u;
        u = static_cast<int>(row[prev_pair + 1u]) - kYuvChromaOffset;
        v = static_cast<int>(row[prev_pair + 3u]) - kYuvChromaOffset;
      }
      const int c = y - kYuvLumaOffset;
      const int rr =
          (kYuvCoeffY * c + kYuvCoeffRV * v + kYuvRoundBias) >> kYuvShiftBits;
      const int gg = (kYuvCoeffY * c - kYuvCoeffGU * u - kYuvCoeffGV * v +
                      kYuvRoundBias) >>
                     kYuvShiftBits;
      const int bb =
          (kYuvCoeffY * c + kYuvCoeffBU * u + kYuvRoundBias) >> kYuvShiftBits;
      r = ClampU8(rr);
      g = ClampU8(gg);
      b = ClampU8(bb);
      break;
    }
  }
}

void RgbToHsv(uint8_t r, uint8_t g, uint8_t b, double& h_deg, uint8_t& s_u8,
              uint8_t& v_u8) noexcept {
  const uint8_t max_c = std::max({r, g, b});
  const uint8_t min_c = std::min({r, g, b});
  const uint8_t delta = static_cast<uint8_t>(max_c - min_c);
  v_u8 = max_c;
  if (max_c == 0 || delta == 0) {
    s_u8 = (max_c == 0) ? 0 : 0;
    h_deg = 0.0;
    return;
  }
  s_u8 = static_cast<uint8_t>(
      (static_cast<uint32_t>(delta) * static_cast<uint32_t>(kByteChannelMax)) /
      max_c);
  double h = 0.0;
  const double d = static_cast<double>(delta);
  if (max_c == r) {
    h = kHsvSectorDeg *
        (static_cast<double>(static_cast<int>(g) - static_cast<int>(b)) / d);
    if (h < kHsvMinHueDeg) h += kHsvMaxHueDeg;
  } else if (max_c == g) {
    h = kHsvSectorDeg *
        (static_cast<double>(static_cast<int>(b) - static_cast<int>(r)) / d +
         2.0);
  } else {
    h = kHsvSectorDeg *
        (static_cast<double>(static_cast<int>(r) - static_cast<int>(g)) / d +
         4.0);
  }
  if (h >= kHsvMaxHueDeg) h -= kHsvMaxHueDeg;
  if (h < kHsvMinHueDeg) h += kHsvMaxHueDeg;
  h_deg = h;
}

bool MatchesPixel(uint8_t r, uint8_t g, uint8_t b,
                  const ColorBlobConfig& cfg) noexcept {
  if (cfg.color_space == "rgb") {
    return r >= cfg.r_min && r <= cfg.r_max && g >= cfg.g_min &&
           g <= cfg.g_max && b >= cfg.b_min && b <= cfg.b_max;
  }
  if (cfg.color_space == "luma") {
    const uint8_t y = RgbToLumaBt601(r, g, b);
    return y >= cfg.luma_min && y <= cfg.luma_max;
  }
  double h = 0.0;
  uint8_t s = 0;
  uint8_t v = 0;
  RgbToHsv(r, g, b, h, s, v);
  if (s < cfg.s_min || s > cfg.s_max || v < cfg.v_min || v > cfg.v_max) {
    return false;
  }
  if (cfg.h_min <= cfg.h_max) {
    return h >= cfg.h_min && h <= cfg.h_max;
  }
  // Wrap-around hue range (e.g. [340, 20] for red).
  return h >= cfg.h_min || h <= cfg.h_max;
}

}  // namespace

ColorBlobStage::ColorBlobStage(std::string id, ColorBlobConfig config)
    : id_(id.empty() ? "color" : std::move(id)), config_(std::move(config)) {}

ColorBlobConfig ColorBlobStage::config() const {
  std::lock_guard lock(mu_);
  return config_;
}

void ColorBlobStage::Configure(const nlohmann::json& j) {
  if (!j.is_object()) {
    throw std::invalid_argument("ColorBlobStage config must be a JSON object");
  }
  ColorBlobConfig next = config();
  if (j.contains("label")) {
    if (!j["label"].is_string()) {
      throw std::invalid_argument("color.label must be a string");
    }
    next.label = j["label"].get<std::string>();
  }
  if (j.contains("class_id")) {
    if (!j["class_id"].is_number_integer()) {
      throw std::invalid_argument("color.class_id must be an integer");
    }
    const int64_t raw = j["class_id"].get<int64_t>();
    if (raw < std::numeric_limits<int32_t>::min() ||
        raw > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument("color.class_id out of int32 range");
    }
    next.class_id = static_cast<int32_t>(raw);
  }
  if (j.contains("color_space")) {
    if (!j["color_space"].is_string()) {
      throw std::invalid_argument("color.color_space must be a string");
    }
    next.color_space = j["color_space"].get<std::string>();
    if (next.color_space != "hsv" && next.color_space != "rgb" &&
        next.color_space != "luma") {
      throw std::invalid_argument(
          "color.color_space must be one of hsv, rgb, luma");
    }
  }
  auto read_double = [&](const char* key, double& dst, double lo, double hi) {
    if (!j.contains(key)) return;
    if (!j[key].is_number() || !std::isfinite(j[key].get<double>())) {
      throw std::invalid_argument(std::string("color.") + key +
                                  " must be a finite number");
    }
    dst = std::clamp(j[key].get<double>(), lo, hi);
  };
  auto read_u8 = [&](const char* key, uint8_t& dst) {
    if (!j.contains(key)) return;
    if (!j[key].is_number_integer()) {
      throw std::invalid_argument(std::string("color.") + key +
                                  " must be an integer");
    }
    const int64_t raw = j[key].get<int64_t>();
    dst = static_cast<uint8_t>(std::clamp<int64_t>(
        raw, 0, static_cast<int64_t>(kByteChannelMax)));
  };

  read_double("h_min", next.h_min, kHsvMinHueDeg, kHsvMaxHueDeg);
  read_double("h_max", next.h_max, kHsvMinHueDeg, kHsvMaxHueDeg);
  read_u8("s_min", next.s_min);
  read_u8("s_max", next.s_max);
  read_u8("v_min", next.v_min);
  read_u8("v_max", next.v_max);

  read_u8("r_min", next.r_min);
  read_u8("r_max", next.r_max);
  read_u8("g_min", next.g_min);
  read_u8("g_max", next.g_max);
  read_u8("b_min", next.b_min);
  read_u8("b_max", next.b_max);

  read_u8("luma_min", next.luma_min);
  read_u8("luma_max", next.luma_max);

  if (j.contains("min_area_px")) {
    if (!j["min_area_px"].is_number_integer()) {
      throw std::invalid_argument("color.min_area_px must be an integer");
    }
    const int64_t raw = j["min_area_px"].get<int64_t>();
    if (raw < 1 || raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("color.min_area_px must be in [1, UINT32_MAX]");
    }
    next.min_area_px = static_cast<uint32_t>(raw);
  }
  if (j.contains("max_area_px")) {
    if (!j["max_area_px"].is_number_integer()) {
      throw std::invalid_argument("color.max_area_px must be an integer");
    }
    const int64_t raw = j["max_area_px"].get<int64_t>();
    if (raw < 0 || raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("color.max_area_px must be in [0, UINT32_MAX]");
    }
    next.max_area_px = static_cast<uint32_t>(raw);
  }
  if (j.contains("decimate")) {
    if (!j["decimate"].is_number_integer()) {
      throw std::invalid_argument("color.decimate must be an integer");
    }
    const int64_t raw = j["decimate"].get<int64_t>();
    next.decimate = static_cast<uint32_t>(std::clamp<int64_t>(
        raw, static_cast<int64_t>(kMinColorBlobDecimate),
        static_cast<int64_t>(kMaxColorBlobDecimate)));
  }
  if (j.contains("max_detections")) {
    if (!j["max_detections"].is_number_integer() ||
        j["max_detections"].get<int64_t>() < 1) {
      throw std::invalid_argument("color.max_detections must be >= 1");
    }
    next.max_detections = static_cast<uint32_t>(std::clamp<int64_t>(
        j["max_detections"].get<int64_t>(), 1, kMaxColorBlobDetections));
  }

  std::lock_guard lock(mu_);
  config_ = std::move(next);
}

void ColorBlobStage::Process(const StageContext& ctx, FrameResult& in_out) {
  if (!ctx.frame.holds_image() || ctx.frame.width() == 0 ||
      ctx.frame.height() == 0 || ctx.frame.data() == nullptr) {
    return;
  }

  // Snapshot config and check out reusable scratch buffers under mu_, then
  // release mu_ before running the full-frame pixel scan and BFS loop.
  ColorBlobConfig cfg;
  std::vector<uint8_t> mask_scratch;
  std::vector<uint32_t> bfs_queue;
  {
    std::lock_guard lock(mu_);
    cfg = config_;
    mask_scratch.swap(mask_scratch_);
    bfs_queue.swap(bfs_queue_);
  }
  struct ScratchReturnGuard {
    std::mutex& mu;
    std::vector<uint8_t>& pool_mask;
    std::vector<uint32_t>& pool_queue;
    std::vector<uint8_t>& local_mask;
    std::vector<uint32_t>& local_queue;
    ~ScratchReturnGuard() {
      std::lock_guard lock(mu);
      if (local_mask.capacity() >= pool_mask.capacity()) {
        pool_mask.swap(local_mask);
      }
      if (local_queue.capacity() >= pool_queue.capacity()) {
        pool_queue.swap(local_queue);
      }
    }
  } scratch_guard{mu_, mask_scratch_, bfs_queue_, mask_scratch, bfs_queue};

  const uint32_t full_w = ctx.frame.width();
  const uint32_t full_h = ctx.frame.height();
  const uint32_t step = std::max<uint32_t>(1, cfg.decimate);
  const uint32_t gw = (full_w + step - 1u) / step;
  const uint32_t gh = (full_h + step - 1u) / step;
  const size_t total = static_cast<size_t>(gw) * gh;

  mask_scratch.assign(total, 0);
  const uint8_t* base = ctx.frame.data();
  const uint32_t stride = ctx.frame.stride();
  const PixelFormat fmt = ctx.frame.format();
  const size_t row_bytes =
      static_cast<size_t>(full_w) * BytesPerPixel(fmt);

  for (uint32_t gy = 0; gy < gh; ++gy) {
    const uint32_t y = gy * step;
    const uint8_t* row = base + static_cast<size_t>(y) * stride;
    uint8_t* mask_row = mask_scratch.data() + static_cast<size_t>(gy) * gw;
    for (uint32_t gx = 0; gx < gw; ++gx) {
      const uint32_t x = gx * step;
      uint8_t r = 0, g = 0, b = 0;
      ReadRgbPixel(row, x, row_bytes, fmt, r, g, b);
      if (MatchesPixel(r, g, b, cfg)) {
        mask_row[gx] = kMaskUnvisited;
      }
    }
  }

  std::vector<GenericDetection> blobs;
  const double step_area = static_cast<double>(step) * step;

  for (uint32_t sy = 0; sy < gh; ++sy) {
    for (uint32_t sx = 0; sx < gw; ++sx) {
      const uint32_t start_idx = sy * gw + sx;
      if (mask_scratch[start_idx] != kMaskUnvisited) continue;

      mask_scratch[start_idx] = kMaskVisited;
      bfs_queue.clear();
      bfs_queue.push_back(start_idx);

      uint32_t min_gx = sx, max_gx = sx;
      uint32_t min_gy = sy, max_gy = sy;
      uint64_t sum_gx = 0;
      uint64_t sum_gy = 0;
      uint32_t count = 0;

      for (size_t head = 0; head < bfs_queue.size(); ++head) {
        const uint32_t cur = bfs_queue[head];
        const uint32_t cx = cur % gw;
        const uint32_t cy = cur / gw;
        ++count;
        sum_gx += cx;
        sum_gy += cy;
        min_gx = std::min(min_gx, cx);
        max_gx = std::max(max_gx, cx);
        min_gy = std::min(min_gy, cy);
        max_gy = std::max(max_gy, cy);

        auto try_push = [&](uint32_t nx, uint32_t ny) {
          const uint32_t nidx = ny * gw + nx;
          if (mask_scratch[nidx] == kMaskUnvisited) {
            mask_scratch[nidx] = kMaskVisited;
            bfs_queue.push_back(nidx);
          }
        };
        if (cx > 0) try_push(cx - 1, cy);
        if (cx + 1 < gw) try_push(cx + 1, cy);
        if (cy > 0) try_push(cx, cy - 1);
        if (cy + 1 < gh) try_push(cx, cy + 1);
      }

      const double area_px = static_cast<double>(count) * step_area;
      if (area_px < static_cast<double>(cfg.min_area_px)) continue;
      if (cfg.max_area_px > 0 &&
          area_px > static_cast<double>(cfg.max_area_px)) {
        continue;
      }

      const double bx = static_cast<double>(min_gx * step);
      const double by = static_cast<double>(min_gy * step);
      const double bw = std::min(
          static_cast<double>(full_w) - bx,
          static_cast<double>((max_gx - min_gx + 1u) * step));
      const double bh = std::min(
          static_cast<double>(full_h) - by,
          static_cast<double>((max_gy - min_gy + 1u) * step));
      const double bbox_area = std::max(1.0, bw * bh);
      const double fill_ratio = std::clamp(area_px / bbox_area, 0.0, 1.0);
      const double cx_px =
          (static_cast<double>(sum_gx) / count + 0.5) * step;
      const double cy_px =
          (static_cast<double>(sum_gy) / count + 0.5) * step;

      GenericDetection det;
      det.kind = DetectionKind::kColorBlob;
      det.id = cfg.class_id;
      det.label = cfg.label;
      det.confidence = fill_ratio;
      det.bbox_px = {bx, by, bw, bh};
      det.bbox_norm = {
          bx / static_cast<double>(full_w),
          by / static_cast<double>(full_h),
          bw / static_cast<double>(full_w),
          bh / static_cast<double>(full_h),
      };
      det.points_px = {{cx_px, cy_px}};
      det.metrics["area_px"] = area_px;
      det.metrics["fill_ratio"] = fill_ratio;
      det.metrics["centroid_x_px"] = cx_px;
      det.metrics["centroid_y_px"] = cy_px;
      blobs.push_back(std::move(det));
    }
  }

  std::sort(blobs.begin(), blobs.end(),
            [](const GenericDetection& a, const GenericDetection& b) {
              const auto it_a = a.metrics.find("area_px");
              const auto it_b = b.metrics.find("area_px");
              const double aa = (it_a != a.metrics.end()) ? it_a->second : 0.0;
              const double ab = (it_b != b.metrics.end()) ? it_b->second : 0.0;
              return aa > ab;
            });
  if (blobs.size() > cfg.max_detections) {
    blobs.resize(cfg.max_detections);
  }
  in_out.objects.insert(in_out.objects.end(),
                        std::make_move_iterator(blobs.begin()),
                        std::make_move_iterator(blobs.end()));
}

}  // namespace vision
