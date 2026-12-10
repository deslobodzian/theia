#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/pipeline_stage.hpp"

namespace vision {

// ColorBlobStage validation & channel bounds.
inline constexpr double kHsvMinHueDeg = 0.0;
inline constexpr double kHsvMaxHueDeg = 360.0;
inline constexpr uint32_t kMinColorBlobDecimate = 1;
inline constexpr uint32_t kMaxColorBlobDecimate = 8;
inline constexpr int64_t kMaxColorBlobDetections = 256;

struct ColorBlobConfig {
  std::string label{"blob"};
  int32_t class_id{0};
  // "hsv", "rgb", or "luma"
  std::string color_space{"hsv"};

  // HSV thresholds (H in [0, 360], S & V in [0, 255]; h_min > h_max wraps
  // around 360 -> 0 for red targets).
  double h_min{kHsvMinHueDeg};
  double h_max{kHsvMaxHueDeg};
  uint8_t s_min{80};
  uint8_t s_max{255};
  uint8_t v_min{50};
  uint8_t v_max{255};

  // RGB thresholds in [0, 255]
  uint8_t r_min{0};
  uint8_t r_max{255};
  uint8_t g_min{0};
  uint8_t g_max{255};
  uint8_t b_min{0};
  uint8_t b_max{255};

  // Luma thresholds in [0, 255]
  uint8_t luma_min{180};
  uint8_t luma_max{255};

  uint32_t min_area_px{64};
  uint32_t max_area_px{0};  // 0 = unlimited
  uint32_t decimate{1};     // 1..8
  uint32_t max_detections{16};
};

// Configurable HSV / RGB / luma connected-component color blob detector
// emitting GenericDetection(kind = kColorBlob).
class ColorBlobStage final : public PipelineStage {
 public:
  explicit ColorBlobStage(std::string id = "color",
                          ColorBlobConfig config = {});
  ~ColorBlobStage() override = default;

  std::string id() const override { return id_; }
  std::string kind() const override { return "color"; }

  void Configure(const nlohmann::json& config) override;
  void Process(const StageContext& ctx, FrameResult& in_out) override;
  ColorBlobConfig config() const;

 private:
  const std::string id_;
  // Protects config_ and reusable scratch buffer pool checkout/return.
  // Never held across full-frame pixel scans or BFS connected-component loops.
  mutable std::mutex mu_;
  ColorBlobConfig config_{};
  std::vector<uint8_t> mask_scratch_;
  std::vector<uint32_t> bfs_queue_;
};

}  // namespace vision
